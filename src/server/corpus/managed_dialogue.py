"""Checkpoint an original dialogue generator without modifying prior generations."""

from . import generations, preparation
from .generator_identity import canonical
from .generator_store import PreservationError, _registry, _selection, _stage_raw, _stat
from .local_files import tree_digest


NORMALIZER = 'ScoutDialogueNormalizer'
ORIGINALS = ('scout_dialogue', 'scout_dialogue_friction')


def growth(prior, proposed):
    if not isinstance(proposed, list) or len(proposed) < len(prior):
        raise ValueError('Cannot shorten a checkpoint')
    for old, new in zip(prior, proposed):
        if old != new:
            raise ValueError('Checkpoint prefix changed')
    for index in range(len(prior), len(proposed)):
        row = proposed[index]
        if type(row) is not dict or set(row) != {'text'}:
            raise ValueError('Malformed appended row')
        if type(row['text']) is not str or not row['text'].strip():
            raise ValueError('Malformed appended text')
    return len(proposed) > len(prior)


class ManagedDialogue:
    def __init__(self, raw, registry, name, registry_bytes, *, plan=None):
        self.plan = plan
        self.path = raw.parent
        self.registry = registry
        self.registry_bytes = registry_bytes
        self.name = name
        try:
            if name not in ORIGINALS or raw != registry.parent / name / 'raw' or registry.name != 'datasets.json':
                raise ValueError('Not an original generator path')
            _stat(raw)  # refuse aliases before touching a lock file
            self._registration()
            with preparation.selection_guard(self.path):
                self._select()
        except Exception:
            raise PreservationError(f'Cannot verify managed original {raw}; check registration, stages and evidence. '
                                    'Use a clean separate workspace or restore a matching verified backup.') from None

    def _registration(self):
        entries, content = _registry(self.registry, self.name)
        if self.name not in entries or content != self.registry_bytes:
            raise ValueError('Missing or changed registration')

    def _select(self):
        self.parent = generations.verified_parent(self.path, NORMALIZER)
        self.rows, self.bindings = _selection(self.path / 'raw', plan=self.plan)
        self.identity = tree_digest(self.path)

    def check(self):
        self._registration()
        if (generations.verified_parent(self.path, NORMALIZER) != self.parent
                or tree_digest(self.path) != self.identity
                or _selection(self.path / 'raw', plan=self.plan) != (self.rows, self.bindings)):
            raise ValueError('Prior selection changed')

    def save(self, rows, bindings):
        try:
            if canonical(bindings[:len(self.rows)]) != canonical(self.bindings):
                raise ValueError('Evidence prefix changed')
            if not growth(self.rows, rows):
                if len(bindings) != len(self.bindings):
                    raise ValueError('Unexpected bindings')
                with preparation.selection_guard(self.path):
                    self.check()
                return
            expected = generations.ordered_digest(rows)
            lease = preparation.reserve(self.path, NORMALIZER, 'append', self.check)
            success = False
            try:
                lease.running()

                def build(stage):
                    _stage_raw(stage / 'raw', rows, self.plan, bindings)

                try:
                    generations.publish(self.path, NORMALIZER, 'append', lease.job_id, build,
                                        append_parent=self.parent, append_digest=expected,
                                        append_plan=self.plan, precommit=self.check)
                except Exception:
                    if not generations.committed(self.path, NORMALIZER, lease.job_id):
                        raise
                self._select()
                if (self.parent != lease.job_id or self.rows != rows or canonical(self.bindings) != canonical(bindings)
                        or generations.ordered_digest(self.rows) != expected):
                    raise ValueError('Unexpected published checkpoint')
                success = True
            finally:
                try:
                    lease.finish(success)
                except Exception:
                    if not success or not generations.committed(self.path, NORMALIZER, lease.job_id):
                        raise
                    print(f'Append {lease.job_id} verified; refresh job status before retrying.')
            print(f'Append {lease.job_id}: raw only. Normalize and tokenize before training.')
        except preparation.Busy:
            raise PreservationError(f'{self.path}: preparation busy. Check the current version before retrying.') from None
        except Exception:
            raise PreservationError(f'Append could not be confirmed at {self.path}. Inspect the selected version '
                                    'and registry before retrying; no automatic replay.') from None
