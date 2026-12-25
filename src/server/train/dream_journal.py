"""Process-crash recovery for a single immutable conversation revision.

The caller holds training and export ownership. Only short compare-and-write
sections hold the conversation transaction. No transcript is copied to intent.
"""
from contextlib import contextmanager, ExitStack
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import shutil
import uuid

import config
from ai_clients import tokenizer
from chat import conversation_store as store
from corpus.bounded import rename_noreplace
from model.export_schema import identifier, validate_contributions
from . import development as dev
from .dream_evidence import classify
from .ownership import Writer
from .publication import _sync, _unique_keys

SCHEMA = 'dream-op-v1'


def boundary(name):
    """Fault-injection seam immediately after each durable boundary."""


def check(ok):
    if not ok:
        raise store.Conflict('Dream evidence changed or is incomplete; preserve files and inspect manually.')


def present(path):
    # Permission and storage errors are not proof of absence.
    try:
        path.lstat()
        return True
    except FileNotFoundError:
        return False


def private_record(path):
    if not present(path):
        return None
    obj = json.loads(dev._plain(path).read_text(encoding='utf-8'), object_pairs_hook=_unique_keys)
    check(isinstance(obj, dict))
    return obj


def private_path(cid, key):
    identifier(key)
    folder = dev._subdir(store.CONVERSATIONS_DIR/'.dream-intents')
    return folder / (hashlib.sha256(cid.encode()).hexdigest() + '-' + key + '.json')


def roots():
    paths = (*dev._roots()[:2], store.CONVERSATIONS_DIR.resolve())
    return [[str(p), p.stat().st_dev, p.stat().st_ino] for p in paths]


@contextmanager
def owned(record):
    # Status and reconciliation must not create roots or load training latest.
    check(record['roots'] == roots())
    with ExitStack() as stack:
        for path in dev._roots()[:2]:
            stack.enter_context(Writer(path, create=False))
        check(record['roots'] == roots())
        yield


def settings(job):
    op = job.operation
    return dict(sft_epochs=job.sft_epochs, dpo_epochs=job.dpo_epochs,
                sft_lr=job.sft_lr, dpo_lr=job.dpo_lr, beta=job.beta,
                rank=getattr(op, 'rank', None), alpha=getattr(op, 'alpha', None),
                threshold=config.LORA_MERGE_EVERY, decay=config.LORA_BASE_DECAY)


def matches(conv, record):
    return (conv and record.get('schema') == SCHEMA and conv['id'] == record['conversation_id']
            and type(record['revision']) is int and record['revision'] >= 0
            and type(conv.get('revision', 0)) is int and conv.get('revision', 0) == record['revision']
            and store.revision_digest(conv) == record['digest'] and record['roots'] == roots())


def transition(conv, record, status):
    conv['dream'] = record
    conv['revision'] = record['revision']
    with store.dream_transition(conv):
        result = store.set_conversation_status(conv['id'], status)
    if (not result or result.get('status') != status or result != conv
            or store.get_conversation(conv['id']) != conv):
        raise RuntimeError(f'Conversation did not enter {status} state')


def reserve(job, observed, previous=None):
    op = job.operation
    cid = job.conversation_id
    record = dict(schema=SCHEMA, operation_id=uuid.uuid4().hex, conversation_id=cid,
                  revision=observed.get('revision', 0), digest=store.revision_digest(observed),
                  prior_status=observed.get('status', 'active'), source=op.source,
                  parent=op.parent, roots=roots(), settings=settings(job), state='reserved')
    if previous:
        # Both writer locks are held from source validation to scheduling.
        decision, _ = Journal(previous).inspect()
        check(decision == 'abort')
        record['previous_operation_id'] = previous['operation_id']
        check(all(record[k] == previous[k] for k in ('revision','digest','parent','source','settings','roots')))
    with store.send_guard(cid), store.transaction():
        conv = store.get_conversation(cid)
        check(matches(conv, record) and record['prior_status'] in ('active', 'full')
              and conv.get('status', 'active') == record['prior_status']
              and conv.get('dream') == observed.get('dream'))
        prior = conv.get('dream')
        if prior is not None:
            check(prior['schema'] == SCHEMA and prior['state'] == 'retryable')
            if previous is None and prior['revision'] == record['revision']:
                raise store.Conflict('Use Retry for this revision, not a new dream.')
            check(previous is None or prior == previous)
            conv.setdefault('dream_history', {})[prior['operation_id']] = prior
        check(record['operation_id'] not in conv.get('dream_history', {}))
        journal = Journal(record)
        check(not present(journal.path))
        transition(conv, record, 'training')
        job.snapshot = deepcopy(conv['messages'])
        op.journal = journal
    boundary('reservation')


def inventory(path):
    dev._subdir(path)
    return {file.name: dev._hash(file) for file in path.iterdir()}


class Journal:
    def __init__(self, record):
        self.record = deepcopy(record)
        self.cid = record['conversation_id']
        self.key = record['operation_id']
        identifier(self.key)
        self.path = private_path(self.cid, self.key)

    def current(self):
        conv = store.get_conversation(self.cid)
        check(matches(conv, self.record) and conv.get('dream') == self.record)
        state = self.record['state']
        expected = {'completed': 'locked', 'retryable': self.record['prior_status']}.get(state, 'training')
        check(conv.get('status', 'active') == expected)
        return conv

    def private(self):
        return private_record(self.path)

    def paths(self, intent):
        root = dev._roots()[1]
        key = intent['id']
        identifier(key)
        if intent['kind'] == 'pending':
            parent = self.record['parent']['generation']
            identifier(parent)
            root = dev._subdir(dev._subdir(root/'.pending')/parent)
        stage = root / ('.dream-' + self.key)
        dest = root / key
        check(str(stage) == intent['stage'] and str(dest) == intent['destination'])
        return stage, dest

    def inspect(self):
        """Classify only reachable states and validate bytes before allowing action."""
        self.current()
        private = self.private()
        state = self.record['state']
        if private is None:
            check('intent' not in self.record and classify('none', state, False, False) == 'abort')
            return 'abort', None
        intent = private['intent']
        expected = dict(self.record, state=private['state'], intent=intent)
        expected.pop('error', None)
        check(private == expected and self.record.get('intent', intent) == intent)
        check(('intent' in self.record) == (state != 'reserved'))
        stage, dest = self.paths(intent)
        has_stage = present(stage)
        decision = classify(private['state'], state, has_stage, present(dest))
        check(decision != 'blocked')
        if has_stage or decision == 'commit':
            self.verify(stage if has_stage else dest, intent, has_stage)
        return decision, intent

    def verify(self, path, intent, staged):
        check(inventory(path) == intent['files'])
        parent = self.record['parent']
        entries = intent['contributions']
        kind = intent['kind']
        if kind == 'direct':
            check(entries == [])
        else:
            check(kind in ('pending', 'lora'))
            validate_contributions(entries)
        if kind != 'pending':
            header = json.loads((path/'manifest.json').read_text(), object_pairs_hook=_unique_keys)
            check(header['generation'] == intent['id'] and header['parent'] == parent
                  and header['kind'] == kind and header.get('contributions', []) == entries)
        if entries:
            # Verify the parent's complete consumption ledger, including a
            # pending record that may since have been consumed by a child.
            root = dev._roots()[1]
            tok = tokenizer.load_tokenizer()
            used = dev._consumed(root, tok, parent)
            for item in entries:
                receipt = used.get(item['id'])
                if kind == 'lora' and not staged:
                    check(receipt is not None)
                if receipt is not None:
                    check(not staged and receipt == (parent, item['token_weight']))
            if kind == 'lora':
                for item in entries[:-1]:
                    directory = dev._subdir(dev._subdir(root/'.pending')/parent['generation'])
                    retained = dev._subdir(directory/item['id'])
                    check(inventory(retained) == intent['inputs'][item['id']])
                    meta = json.loads((retained/'record.json').read_text(), object_pairs_hook=_unique_keys)
                    check(meta['id'] == item['id'] and meta['token_weight'] == item['token_weight']
                          and meta['parent'] == parent and meta['rank'] == self.record['settings']['rank']
                          and meta['alpha'] == self.record['settings']['alpha']
                          and meta['sha256'] == intent['inputs'][item['id']]['state.pt'])
            if kind == 'pending':
                meta = json.loads((path/'record.json').read_text(), object_pairs_hook=_unique_keys)
                check(meta['parent'] == parent and meta['id'] == intent['id']
                      and entries == [dict(id=meta['id'], token_weight=meta['token_weight'])]
                      and meta['sha256'] == intent['files']['state.pt'])

    @contextmanager
    def stage(self, dest, kind, contributions):
        # Automatic scratch cleanup applies only BEFORE durable intent. Install
        # a separate verified hidden stage so exceptions cannot erase proof.
        check(not present(dest))
        stage = dest.parent / ('.dream-' + self.key)
        with dev.fresh_stage(stage) as scratch:
            yield scratch
            for file in scratch.iterdir():
                with dev._plain(file).open('rb') as fd:
                    os.fsync(fd.fileno())
            _sync(scratch)
        _sync(stage.parent)
        boundary('staged')
        intent = dict(id=dest.name, kind=kind, stage=str(stage), destination=str(dest),
                      files=inventory(stage), contributions=contributions)
        if kind == 'lora':
            pending = dest.parent/'.pending'/self.record['parent']['generation']
            intent['inputs'] = {r['id']: inventory(pending/r['id']) for r in contributions[:-1]}
        check(self.paths(intent) == (stage, dest))
        with store.transaction():
            conv = self.current()
            check(self.private() is None and not present(dest))
            proposal = dict(self.record, state='intent', intent=intent)
            store.write_json(self.path, proposal)
            boundary('private_intent')
            self.save(conv, proposal)
            boundary('conversation_intent')
            self.current()
            check(self.private() == self.record)
            rename_noreplace(stage, dest)
            boundary('rename')
        self.commit(intent)

    def save(self, conv, record):
        conv['dream'] = record
        store.save_conversation(conv)
        self.record = record

    def commit(self, intent):
        _, dest = self.paths(intent)
        _sync(dest.parent)
        boundary('parent_sync')
        with store.transaction():
            conv = self.current()
            private = self.private()
            check(private in (self.record, dict(self.record, state='committed')))
            committed = dict(self.record, state='committed')
            if private != committed:
                store.write_json(self.path, committed)
                boundary('private_commit')
            if self.record != committed:
                self.save(conv, committed)
                boundary('conversation_commit')
        self.verify(dest, intent, False)

    def complete(self):
        with store.transaction():
            conv = self.current()
            check(self.record['state'] == 'committed' and self.private() == self.record)
            final = dict(self.record, state='completed')
            transition(conv, final, 'locked')
            self.record = final
            boundary('locked')

    def abort(self, intent):
        with store.transaction():
            conv = self.current()
            if self.record['state'] != 'retryable':
                if intent:
                    aborted = dict(self.record, state='aborted', intent=intent)
                    store.write_json(self.path, aborted)
                    boundary('private_abort')
                receipt = dict(self.record, state='retryable', error='Dream stopped before publication.')
                if intent:
                    receipt['intent'] = intent
                transition(conv, receipt, self.record['prior_status'])
                self.record = receipt
                boundary('rollback')
        if intent:
            stage, _ = self.paths(intent)
            if stage.exists():
                shutil.rmtree(stage)
                _sync(stage.parent)
                boundary('cleanup')

    def reconcile(self):
        decision, intent = self.inspect()
        if decision == 'abort':
            verify_retry_source(self.record)
            self.abort(intent)
        elif self.record['state'] != 'completed':
            self.commit(intent)
            self.complete()
        return decision, intent


def snapshot(record, state, *, intent=None, verified=False, action=None, error=None, job=None):
    data = job.status() if job else dict(progress=0, sft_steps=0, dpo_steps=0, use_lora=None, elapsed=None)
    phase = {'idle': 'none', 'completed': 'done', 'running': data.get('phase', 'pending')}.get(state, 'failed')
    candidate = intent or record.get('intent') or {}
    if not isinstance(candidate, dict):
        candidate = {}
    pending = candidate.get('kind') == 'pending'
    key = candidate.get('id')
    outcome = ('pending' if pending else 'published') if verified else None
    result = 'verified' if verified else ('uncommitted' if state == 'retryable' else 'unknown')
    return dict(data, phase=phase, state=state, operation_id=record.get('operation_id'),
                previous_operation_id=record.get('previous_operation_id'), revision=record.get('revision'),
                source=record.get('source'), allowed_action=action, commit_status=result,
                running=state == 'running', completed=state not in ('running', 'idle'), error=error,
                outcome=outcome, generation=key if verified and not pending else None,
                contribution_id=key if verified and pending else None,
                candidate_generation=key if not verified and not pending else None,
                candidate_contribution_id=key if not verified and pending else None)


def resolved(record, decision, intent, job=None):
    if record['state'] == 'completed':
        return snapshot(record, 'completed', intent=intent, verified=True, job=job)
    if record['state'] == 'retryable':
        return snapshot(record, 'retryable', intent=intent, action='retry', job=job,
                        error='No publication. Retry explicitly with the same source and settings.')
    return snapshot(record, 'needs_reconciliation', intent=intent, verified=decision == 'commit',
                    action='reconcile', job=job, error='Interrupted dream. Reconcile this operation before continuing.')


def discover(cid, requested, job):
    from .ownership import WriterBusy
    record = {}
    try:
        conv = store.get_conversation(cid)
        if not conv and requested:
            evidence = private_record(private_path(cid, requested))
            if evidence and evidence.get('conversation_id') == cid and evidence.get('operation_id') == requested:
                record = evidence
        check(conv and conv.get('id') == cid)
        record = conv.get('dream', {})
        check('dream' not in conv or (isinstance(record, dict) and record))
        if requested is not None and requested != record.get('operation_id'):
            prior = conv.get('dream_history', {}).get(requested)
            if not prior:
                raise LookupError
            return snapshot(prior, 'retryable', error='Superseded operation. Refresh for the current attempt.')
        if not record:
            check(conv.get('status') != 'training')
            return snapshot({}, 'idle')
        check(isinstance(record, dict) and record.get('schema') == SCHEMA)
        if record['state'] == 'retryable' and record['revision'] != conv.get('revision', 0):
            check(conv.get('status', 'active') in ('active', 'full') and conv['revision'] > record['revision'])
            if not requested:
                return snapshot({}, 'idle')
            return snapshot(record, 'retryable', error='An older revision was aborted.')
        check(matches(conv, record))
        if job and (not job.operation.journal or job.operation.journal.key != record['operation_id']):
            job = None
        if job and job.is_alive() and not job.completed:
            return snapshot(record, 'running', job=job)
        with owned(record):
            decision, intent = Journal(record).inspect()
            if decision == 'abort':
                verify_retry_source(record)
            return resolved(record, decision, intent, job)
    except WriterBusy:
        return snapshot(record, 'busy', action='refresh', error='Writer busy. Refresh later.')
    except LookupError as exc:
        if type(exc) is LookupError:
            raise
    except Exception:
        pass
    return snapshot(record if isinstance(record, dict) else {}, 'blocked',
                    error='Unable to prove dream state. Preserve files and inspect manually.')


def verify_retry_source(record):
    from .dream_cycle import DreamCycleJob
    job = DreamCycleJob(record['conversation_id'], source=record['source'])
    training, exports = dev._roots()[:2]
    parent = record['parent']
    if parent['type'] == 'training':
        check(dev._hash(training/'latest.pt') == parent['sha256'])
    else:
        identifier(parent['generation'])
        path = dev._subdir(exports/parent['generation'])
        check(dev._hash(path/'manifest.json') == parent['manifest_sha256'])
        _, manifest = dev.codec.load_bundle(path, tokenizer.load_tokenizer())
        if manifest['kind'] == 'frozen':
            job.operation.rank, job.operation.alpha = config.LORA_RANK, config.LORA_ALPHA
        elif manifest['kind'] == 'lora':
            job.operation.rank = manifest['adapter']['rank']
            job.operation.alpha = manifest['adapter']['alpha']
    check(record['settings'] == settings(job))
