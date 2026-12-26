"""Generator resume evidence. No prompt or dialogue text in the sidecar."""
from hashlib import sha256
import json
import math
import random


FILE = 'generator-provenance.json'
SCHEMA = 'dialogue-occurrences-v1'


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(',', ':')).encode('utf-8')


def digest(value):
    return sha256(canonical(value)).hexdigest()


def text_hash(text):
    return sha256(text.encode('utf-8')).hexdigest()


def slots(n, size, seed, choices, weights, fixed):
    if size < 1 or n < 0:
        raise ValueError('Invalid plan size')
    shuffle = random.Random(seed)
    temperatures = random.Random(seed)
    for cycle in range((n + size - 1) // size):
        order = list(range(size))
        shuffle.shuffle(order)
        for offset, index in enumerate(order):
            if cycle * size + offset >= n:
                return
            temp = fixed if fixed is not None else temperatures.choices(choices, weights=weights)[0]
            yield cycle, index, temp


def make_plan(name, seeds, seed, system, template, model, limit, choices, weights, fixed):
    if not seeds or fixed is not None and not math.isfinite(fixed):
        from .generator_store import PreservationError
        raise PreservationError('Expected situation seeds and a finite temperature.')
    return dict(schema=SCHEMA, generator=name, seeds=[text_hash(v) for v in seeds], seed=seed,
                system=text_hash(system), template=text_hash(template), model=text_hash(model),
                users=[text_hash(template.format(situation=v)) for v in seeds], limit=limit,
                normalization=1, validation=1, choices=choices, weights=weights, fixed=fixed)


def planned(plan, count):
    return slots(count, len(plan['seeds']), plan['seed'], plan['choices'], plan['weights'], plan['fixed'])


def binding(plan, slot, ordinal, text):
    cycle, index, temperature = slot
    request = dict(system=plan['system'], user=plan['users'][index], model=plan['model'],
                   temperature=temperature, num_predict=plan['limit'])
    return dict(ordinal=ordinal, cycle=cycle, index=index, temperature=temperature,
                request_sha256=digest(request), output_sha256=text_hash(text))


def _document(plan, bindings):
    return dict(schema=SCHEMA, plan=plan, plan_sha256=digest(plan), bindings=bindings,
                bindings_sha256=digest(bindings))


def _check_plan(plan):
    if set(plan) != {'schema','generator','seeds','seed','system','template','model','users','limit',
                     'normalization','validation','choices','weights','fixed'}:
        raise ValueError('Invalid plan fields')
    if (plan['schema'] != SCHEMA or plan['generator'] not in ('scout_dialogue', 'scout_dialogue_friction')
            or type(plan['seed']) is not int or not isinstance(plan['seeds'], list) or not plan['seeds']
            or not isinstance(plan['users'], list) or len(plan['seeds']) != len(plan['users'])):
        raise ValueError('Invalid plan')
    for key in ('normalization','validation','limit'):
        if type(plan[key]) is not int or plan[key] < 1:
            raise ValueError('Invalid plan version or limit')
    for value in (plan['system'], plan['template'], plan['model'], *plan['seeds'], *plan['users']):
        if len(value) != 64 or bytes.fromhex(value).hex() != value:
            raise ValueError('Invalid fingerprint')
    if (not plan['choices'] or len(plan['choices']) != len(plan['weights'])
            or any(type(v) not in (float, int) for v in plan['choices'] + plan['weights'])
            or any(v <= 0 for v in plan['weights'])
            or plan['fixed'] is not None and type(plan['fixed']) not in (float, int)):
        raise ValueError('Invalid sampling policy')


def read_evidence(raw, rows, plan=None):
    """Validate historical evidence internally; resume also requires the exact current plan."""
    from .generator_store import PreservationError, _unique
    path = raw / FILE
    try:
        if not path.is_symlink() and not path.exists():
            if rows and plan is not None:
                raise ValueError('Missing evidence')
            return []
        if path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1:
            raise ValueError('Invalid evidence path')
        doc = json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=_unique)
        saved, bindings = doc['plan'], doc['bindings']
        _check_plan(saved)
        if plan is not None and canonical(plan) != canonical(saved):
            raise ValueError('Changed plan')
        if not isinstance(bindings, list) or len(bindings) != len(rows) or doc != _document(saved, bindings):
            raise ValueError('Unverified bindings')
        pending = {}
        for ordinal, entry in enumerate(bindings):
            cycle, index = entry['cycle'], entry['index']
            if (type(cycle) is not int or cycle < 0 or type(index) is not int
                    or not 0 <= index < len(saved['seeds']) or (cycle, index) in pending):
                raise ValueError('Invalid occurrence')
            pending[cycle, index] = ordinal
        # Physical order can differ from request order after a retry.
        limit = (1 + max((c for c, _ in pending), default=-1)) * len(saved['seeds'])
        for slot in planned(saved, limit):
            ordinal = pending.pop(slot[:2], None)
            if ordinal is not None:
                expected = binding(saved, slot, ordinal, rows[ordinal]['text'])
                if canonical(expected) != canonical(bindings[ordinal]):
                    raise ValueError('Mismatched binding')
            if not pending:
                break
        if pending:
            raise ValueError('Unknown occurrence')
        return bindings
    except Exception:
        raise PreservationError(f'Cannot verify {path}. Restore matching raw data and evidence or use a fresh workspace.') from None


def write_evidence(raw, rows, plan, bindings):
    with (raw / FILE).open('xb') as output:
        output.write(canonical(_document(plan, bindings)) + b'\n')
    if read_evidence(raw, rows, plan) != bindings:
        from .generator_store import PreservationError
        raise PreservationError('Staged generator evidence mismatch')
