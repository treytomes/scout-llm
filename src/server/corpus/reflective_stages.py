"""Fresh, independently published reflective stages (#31 R-3).

The digest covers ordered, fixed-width ASCII unit IDs without separators.
It links stages; it does not authenticate their contents.
"""
from hashlib import sha256
import json
from pathlib import Path

import datasets

from .bounded import check_text, fresh_stage, unique_ids, write_splits


_VERSION = 'reflective-unit-v1'
_IDENTITY = {key: datasets.Value('string') for key in ('boundary_version', 'unit_id')}
_NORMALIZED = datasets.Features({**_IDENTITY, 'source': datasets.Value('string'),
                                 'chunk': datasets.Value('string')})
_TOKENIZED = datasets.Features({**_IDENTITY, 'tokens': datasets.Sequence(datasets.Value('int64'))})


def _split_name(split):
    if not isinstance(split, str) or not split or Path(split).name != split or split == '..':
        raise ValueError(f'Invalid reflective split name: {split!r}')
    return split


def _inspect(directory, name, data, *, tokenized):
    # Keep the #22 row contract shared with the planner and trainer.
    from .models.packed_chunk_dataset import validate_unit

    if not isinstance(data, datasets.DatasetDict) or not data:
        raise ValueError(f'{directory}: expected a nonempty reflective DatasetDict')
    splits = {}
    for split, rows in data.items():
        _split_name(split)
        if not tokenized:
            for kind in ('reports', 'deferred'):
                evidence = directory / kind / f'{split}.jsonl'
                if not evidence.is_file() or (kind == 'reports' and not evidence.stat().st_size):
                    raise ValueError(f'{evidence}: missing reflective evidence')
        digest = sha256()
        count = 0
        with unique_ids() as seen:
            for count, row in enumerate(rows, 1):
                location = f'{directory}/{split} row {count - 1}'
                validate_unit(row, seen, location, tokenized=tokenized)
                if tokenized:
                    ids = row['tokens']
                    if not 64 <= len(ids) <= 16384 or any(type(i) is not int or i < 0 for i in ids):
                        raise ValueError(f'{location}: invalid reflective tokens')
                else:
                    check_text(row['chunk'], location)
                digest.update(row['unit_id'].encode('ascii'))
        if not count:
            raise ValueError(f'{directory}/{split}: no accepted reflective units')
        splits[split] = {'rows': count, 'unit_ids_sha256': digest.hexdigest()}
    return {'dataset': name, 'boundary_version': _VERSION, 'splits': splits}


def _read(path, *, tokenized=False):
    directory = path / ('tokenized' if tokenized else 'normalized')
    try:
        if directory.is_symlink():
            raise ValueError('stage must not alias another directory')
        manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
        data = datasets.load_from_disk(directory)
        physical = _inspect(directory, path.name, data, tokenized=tokenized)
        # JSON comparison also distinguishes integer counts from booleans/floats.
        if json.dumps(manifest, sort_keys=True) != json.dumps(physical, sort_keys=True):
            raise ValueError('manifest does not match physical rows')
    except Exception as exc:
        # HF/Arrow can raise multiple exception types for absent or damaged shards.
        raise ValueError(f'{directory}: missing or invalid reflective stage ({exc}); '
                         'fresh normalization from original source required') from exc
    return data, physical


def verify(path: Path, *, tokenized=False):
    """Require complete normalized evidence and, when requested, its matching tokens."""
    _, normalized = _read(path)
    if tokenized:
        _, encoded = _read(path, tokenized=True)
        if encoded != normalized:
            raise ValueError(f'{path}: reflective stages do not match; rebuild in a fresh destination')


def _complete(stage, name, splits, *, normalized=None):
    tokenized = normalized is not None
    write_splits(stage, splits, _TOKENIZED if tokenized else _NORMALIZED)
    manifest = _inspect(stage, name, datasets.load_from_disk(stage), tokenized=tokenized)
    if set(manifest['splits']) != set(splits) or (tokenized and manifest != normalized):
        raise ValueError(f'{stage}: reflective output does not match input splits or units')
    (stage / 'manifest.json').write_text(json.dumps(manifest, sort_keys=True) + '\n', encoding='utf-8')


def normalize(path: Path, normalizer, tokenizer):
    with fresh_stage(path / 'normalized') as stage:
        raw = datasets.load_from_disk(path / 'raw')
        if isinstance(raw, datasets.Dataset):
            raw = {'train': raw}
        (stage / 'reports').mkdir()
        (stage / 'deferred').mkdir()

        def units(split, rows):
            with ((stage / 'reports' / f'{split}.jsonl').open('x', encoding='utf-8') as report,
                  (stage / 'deferred' / f'{split}.jsonl').open('x', encoding='utf-8') as deferred):
                yield from normalizer.iter_units(rows, dataset_name=path.name, split=split,
                                                 tokenizer=tokenizer, report=report, deferred=deferred)

        splits = {_split_name(split): units(split, rows) for split, rows in raw.items()}
        _complete(stage, path.name, splits)


def tokenize(path: Path, tokenizer):
    with fresh_stage(path / 'tokenized') as stage:
        data, normalized = _read(path)

        def encode(split, rows):
            for index, row in enumerate(rows):
                tokens = tokenizer.encode(row['chunk'], add_special_tokens=False)
                if getattr(tokenizer, 'eos_token_id', None) in tokens:
                    raise ValueError(f'{path.name}/{split} row {index}: unexpected reflective EOS')
                yield {'tokens': tokens, 'boundary_version': row['boundary_version'],
                       'unit_id': row['unit_id']}

        splits = {split: encode(split, rows) for split, rows in data.items()}
        _complete(stage, path.name, splits, normalized=normalized)
