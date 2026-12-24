"""#31 R-3 / AC-2: isolated synthetic reflective generations."""
from hashlib import sha256
import json

import datasets
import pytest

from corpus import reflective_stages as stages


class Characters:
    eos_token_id = 0
    vocab_size = 65536

    def encode(self, text, *, add_special_tokens):
        assert add_special_tokens is False
        return list(map(ord, text))


class Units:
    def iter_units(self, rows, *, dataset_name, split, tokenizer, report, deferred):
        for i, row in enumerate(rows):
            text = row['text']
            key = json.dumps([dataset_name, split, i, 0, text], ensure_ascii=False, separators=(',', ':'))
            print(json.dumps({'index': i, 'split': split}), file=report)
            if not text:
                print(json.dumps({'index': i}), file=deferred)
                continue
            yield dict(source='synthetic', chunk=text, boundary_version='reflective-unit-v1',
                       unit_id=sha256(key.encode()).hexdigest())


def raw(root, single=False):
    data = datasets.Dataset.from_dict({'text': ['é' * 64, '', 'b' * 65]})
    if not single:
        data = datasets.DatasetDict(train=data, validation=data)
    data.save_to_disk(root / 'raw')
    return root


def snapshot(root):
    return {p.relative_to(root): sha256(p.read_bytes()).digest()
            for p in root.rglob('*') if p.is_file()}


@pytest.mark.parametrize('single', [True, False])
def test_round_trip_and_no_overwrite(tmp_path, single):
    root = raw(tmp_path, single)
    original = snapshot(root / 'raw')
    stages.normalize(root, Units(), Characters())
    norm = root / 'normalized'
    stages.verify(root)
    with pytest.raises(ValueError):
        stages.verify(root, tokenized=True)
    before = snapshot(norm)
    stages.tokenize(root, Characters())
    stages.verify(root, tokenized=True)
    assert snapshot(norm) == before
    assert snapshot(root / 'raw') == original
    token = root / 'tokenized'
    assert (norm / 'manifest.json').read_bytes() == (token / 'manifest.json').read_bytes()
    data = datasets.load_from_disk(norm)
    encoded = datasets.load_from_disk(token)
    assert set(data) == ({'train'} if single else {'train', 'validation'})
    for split in data:
        assert len(data[split]) == len(encoded[split]) == 2
        assert len((norm / 'reports' / f'{split}.jsonl').read_text().splitlines()) == 3
        assert (norm / 'deferred' / f'{split}.jsonl').read_text().strip() == '{"index": 1}'
        for row, output in zip(data[split], encoded[split], strict=True):
            assert output == dict(tokens=list(map(ord, row['chunk'])),
                                  unit_id=row['unit_id'], boundary_version=row['boundary_version'])
    prior = snapshot(root)
    with pytest.raises(FileExistsError):
        stages.normalize(root, None, None)
    with pytest.raises(FileExistsError):
        stages.tokenize(root, None)
    assert snapshot(root) == prior


def test_staging_and_anonymous_directory_are_not_complete(tmp_path):
    root = raw(tmp_path)
    stages.normalize(root, Units(), Characters())
    norm = root / 'normalized'
    norm.rename(root / '.normalized.partial')
    with pytest.raises(ValueError):
        stages.verify(root)
    norm.mkdir()
    with pytest.raises(ValueError):
        stages.verify(root)
    with pytest.raises(ValueError):
        stages.tokenize(root, Characters())
    assert not (root / 'tokenized').exists()


@pytest.mark.parametrize('tokenized', [False, True])
def test_interruption_before_publication(tmp_path, monkeypatch, tokenized):
    root = raw(tmp_path)
    if tokenized:
        stages.normalize(root, Units(), Characters())
    prior = snapshot(root)
    write = stages.write_splits

    def interrupt(*args, **kwargs):
        write(*args, **kwargs)
        raise InterruptedError('after writing data')

    monkeypatch.setattr(stages, 'write_splits', interrupt)
    with pytest.raises(InterruptedError):
        if tokenized:
            stages.tokenize(root, Characters())
        else:
            stages.normalize(root, Units(), Characters())
    assert snapshot(root) == prior
    assert not (root / ('tokenized' if tokenized else 'normalized')).exists()


def test_concurrent_destination_is_not_replaced(tmp_path, monkeypatch):
    root = raw(tmp_path)
    write = stages.write_splits
    final = root / 'normalized'

    def collision(*args, **kwargs):
        write(*args, **kwargs)
        final.mkdir()

    monkeypatch.setattr(stages, 'write_splits', collision)
    with pytest.raises(FileExistsError):
        stages.normalize(root, Units(), Characters())
    assert list(final.iterdir()) == []


def test_duplicate_in_last_split_blocks_publication(tmp_path):
    class Duplicate(Units):
        def iter_units(self, rows, **kwargs):
            for row in super().iter_units(rows, **kwargs):
                if kwargs['split'] == 'validation':
                    row['unit_id'] = 'a' * 64
                yield row

    root = raw(tmp_path)
    prior = snapshot(root)
    with pytest.raises(ValueError, match='duplicate'):
        stages.normalize(root, Duplicate(), Characters())
    assert not (root / 'normalized').exists()
    assert snapshot(root) == prior


@pytest.mark.parametrize('change', ['count', 'digest', 'dataset', 'version', 'split', 'report', 'deferred'])
def test_normalized_evidence(tmp_path, change):
    root = raw(tmp_path)
    stages.normalize(root, Units(), Characters())
    norm = root / 'normalized'
    manifest = norm / 'manifest.json'
    doc = json.loads(manifest.read_text())
    info = doc['splits']['validation']
    if change == 'count':
        info['rows'] += 1
    elif change == 'digest':
        info['unit_ids_sha256'] = '0' * 64
    elif change == 'dataset':
        doc['dataset'] += '-old'
    elif change == 'version':
        doc['boundary_version'] = 'old'
    elif change == 'split':
        del doc['splits']['validation']
    else:
        (norm / ('reports' if change == 'report' else 'deferred') / 'validation.jsonl').unlink()
    manifest.write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        stages.verify(root)


@pytest.mark.parametrize('change', ['duplicate', 'reverse', 'version', 'missing', 'manifest', 'cross_stage'])
def test_verify_tokenized_physical_rows(tmp_path, change):
    root = raw(tmp_path)
    stages.normalize(root, Units(), Characters())
    stages.tokenize(root, Characters())
    token = root / 'tokenized'
    manifest = token / 'manifest.json'
    if change == 'manifest':
        manifest.write_text('broken')
    else:
        split = token / 'validation'
        rows = list(datasets.load_from_disk(split))
        split.rename(root / 'prior')
        if change == 'duplicate':
            rows[1] = rows[0]
        elif change in ('reverse', 'cross_stage'):
            rows.reverse()
            if change == 'cross_stage':
                doc = json.loads(manifest.read_text())
                digest = sha256(''.join(row['unit_id'] for row in rows).encode()).hexdigest()
                doc['splits']['validation']['unit_ids_sha256'] = digest
                manifest.write_text(json.dumps(doc))
        elif change == 'version':
            rows[1]['boundary_version'] = None
        elif change == 'missing':
            rows.pop()
        datasets.Dataset.from_list(rows).save_to_disk(split)
    stages.verify(root)
    with pytest.raises(ValueError):
        stages.verify(root, tokenized=True)
