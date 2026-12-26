"""#35 R-4: disposable raw and managed HF publications, no model calls."""
import json

import datasets as hf
import pytest

from corpus import generations, generator_identity as identity, generator_store
from corpus.generator_store import GeneratorStore, PreservationError
from corpus.local_files import tree_digest

NORMALIZER = 'ScoutDialogueNormalizer'
FILE = 'generator-provenance.json'


@pytest.mark.parametrize('flat', [True, False])
@pytest.mark.parametrize('name', ['scout_dialogue', 'scout_dialogue_friction'])
def test_readiness_checks_evidence_before_preparation(tmp_path, name, flat):
    path = tmp_path / name
    data = hf.Dataset.from_dict({'text': ['same']})
    (data if flat else hf.DatasetDict(train=data)).save_to_disk(path / 'raw')
    assert generations.inspect(path, NORMALIZER) == (True, False, False)
    (path / 'raw' / FILE).write_bytes(b'{}')
    before = tree_digest(path)
    assert generations.inspect(path, NORMALIZER) == (False, False, False)
    assert generations.inspect(path, None) == (False, False, False)
    with pytest.raises(FileNotFoundError):
        generations.check(path, NORMALIZER, 'normalize')
    assert tree_digest(path) == before


@pytest.fixture
def plan():
    return identity.make_plan('scout_dialogue', ['a', 'a'], 42, 'system', '{situation}',
                              'teacher', 100, [0.7], [1], None)


def rows(n):
    return [{'text': 'same'} for _ in range(n)]


def bindings(plan, *order):
    slots = list(identity.planned(plan, max(order) + 1))
    return [identity.binding(plan, slots[slot], ordinal, 'same') for ordinal, slot in enumerate(order)]


def normalize(stage):
    hf.Dataset.from_dict({'source': ['s'], 'chunk': ['same']}).save_to_disk(stage / 'normalized')


def tokenize(stage):
    hf.Dataset.from_dict({'tokens': [[1]]}).save_to_disk(stage / 'tokenized')


def original(tmp_path, plan, managed, *, bound=True):
    path = tmp_path / plan['generator']
    registry = tmp_path / 'datasets.json'
    registry.write_text(json.dumps({path.name: {'normalizer': NORMALIZER}}))
    hf.Dataset.from_list(rows(1)).save_to_disk(path / 'raw')
    if bound:
        identity.write_evidence(path / 'raw', rows(1), plan, bindings(plan, 0))
    if managed:
        generations.publish(path, NORMALIZER, 'normalize', 'parent', normalize)
    return path, registry


@pytest.mark.parametrize('managed', [False, True])
def test_equal_text_prefix_and_no_growth(tmp_path, plan, managed):
    path, registry = original(tmp_path, plan, managed)
    raw = path / 'raw'
    store = GeneratorStore(raw, registry, path.name, plan=plan)
    before = tree_digest(path), raw.stat().st_ino
    store.save(rows(1))
    assert (tree_digest(path), raw.stat().st_ino) == before
    # Valid as a standalone selection but it silently reassigns the first success.
    store.bindings[:] = bindings(plan, 1, 0)
    with pytest.raises(PreservationError):
        store.save(rows(2))
    assert (tree_digest(path), raw.stat().st_ino) == before
    store.bindings[:] = bindings(plan, 0, 1)
    store.save(rows(2))
    assert hf.load_from_disk(raw)['train'].column_names == ['text']
    assert generations.inspect(path, NORMALIZER) == (True, False, False)
    assert identity.read_evidence(raw, rows(2), plan) == bindings(plan, 0, 1)
    digest = tree_digest(raw)
    generations.publish(path, NORMALIZER, 'normalize', 'prepared', normalize)
    generations.publish(path, NORMALIZER, 'tokenize', 'full', tokenize)
    assert generations.inspect(path, NORMALIZER) == (True, True, True)
    assert tree_digest(raw) == digest
    (raw / FILE).unlink()
    assert generations.inspect(path, NORMALIZER) == (False, False, False)


@pytest.mark.parametrize('managed', [False, True])
@pytest.mark.parametrize('fault', ['damaged_stage', 'before', 'after'])
def test_interruption_selects_complete_pair(tmp_path, plan, managed, fault, monkeypatch):
    path, registry = original(tmp_path, plan, managed)
    raw = path / 'raw'
    store = GeneratorStore(raw, registry, path.name, plan=plan)
    store.bindings.append(bindings(plan, 0, 1)[1])
    before = tree_digest(path)
    if fault == 'damaged_stage':
        write = identity.write_evidence

        def interrupt(stage, *args):
            write(stage, *args)
            (stage / FILE).write_bytes(b'{}')

        monkeypatch.setattr(identity, 'write_evidence', interrupt)
    else:
        module, attr = (generations, '_exchange') if managed else (generator_store, 'exchange')
        exchange = getattr(module, attr)

        def interrupt(stage, selected):
            if fault == 'after':
                exchange(stage, selected)
            raise OSError('interruption')

        monkeypatch.setattr(module, attr, interrupt)
    if managed and fault == 'after':
        store.save(rows(2))  # #62 verifies an ambiguous commit
    else:
        with pytest.raises(PreservationError):
            store.save(rows(2))
    reopened = GeneratorStore(raw, registry, path.name, plan=plan)
    count = 2 if fault == 'after' else 1
    assert reopened.rows == rows(count)
    assert reopened.bindings == bindings(plan, *range(count))
    assert (tree_digest(path) == before) == (count == 1)


@pytest.mark.parametrize('fault', ['drop', 'adopt', 'reassign', 'no_plan'])
def test_low_level_append_cannot_bypass_identity(tmp_path, plan, fault):
    path, registry = original(tmp_path, plan, True, bound=fault != 'adopt')
    before = tree_digest(path)
    if fault == 'adopt':
        assert generations.inspect(path, NORMALIZER) == (True, True, False)
        with pytest.raises(PreservationError):
            GeneratorStore(path / 'raw', registry, path.name, plan=plan)

    def build(stage):
        raw = stage / 'raw'
        hf.DatasetDict(train=hf.Dataset.from_list(rows(2))).save_to_disk(raw)
        if fault != 'drop':
            order = (1, 0) if fault == 'reassign' else (0, 1)
            identity.write_evidence(raw, rows(2), plan, bindings(plan, *order))

    with pytest.raises((ValueError, PreservationError)):
        generations.publish(path, NORMALIZER, 'append', 'child', build,
                            append_parent='parent', append_digest=generations.ordered_digest(rows(2)),
                            append_plan=None if fault in ('adopt', 'no_plan') else plan)
    assert tree_digest(path) == before


@pytest.mark.parametrize('managed', [False, True])
def test_plan_free_growth_cannot_drop_evidence(tmp_path, plan, managed):
    path, registry = original(tmp_path, plan, managed)
    before = tree_digest(path)
    store = GeneratorStore(path / 'raw', registry, path.name)
    with pytest.raises(PreservationError):
        store.save(rows(2))
    assert tree_digest(path) == before


def test_train_sidecar_must_be_at_root(tmp_path, plan):
    raw = tmp_path / plan['generator'] / 'raw'
    hf.DatasetDict(train=hf.Dataset.from_list(rows(1))).save_to_disk(raw)
    identity.write_evidence(raw / 'train', rows(1), plan, bindings(plan, 0))
    with pytest.raises(PreservationError):
        generator_store.load_existing(raw)
    assert generations.inspect(raw.parent, NORMALIZER) == (False, False, False)
