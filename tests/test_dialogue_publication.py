"""#32: operator entry point on disposable HF datasets."""
import hashlib
import json
import sys
from types import SimpleNamespace

import datasets as hf
import pytest

from scripts import merge_dialogue_datasets as cli
import config
from corpus.dataset_repository import DatasetRepository
from corpus.models.dataset import Dataset


def snapshot(path):
    return {p.relative_to(path): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in path.rglob('*') if p.is_file()}


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(config, 'DATASETS_PATH', tmp_path)
    monkeypatch.setattr(Dataset, '_root', tmp_path)
    registry = tmp_path / 'datasets.json'
    registry.write_text(json.dumps({name: {'normalizer': 'ScoutDialogueNormalizer'}
                                    for name in ('blend', 'other', 'scout_dialogue')}))
    monkeypatch.setattr(DatasetRepository, '_dataset_file', registry)
    for i, name in enumerate(('scout_dialogue', 'scout_dialogue_friction')):
        path = tmp_path / name / 'raw'
        splits = ['train', 'validation'] if i else ['train', 'test']
        hf.DatasetDict({s: hf.Dataset.from_list([{'text': name + s, 'id': i}])
                        for s in splits}).save_to_disk(path)
        monkeypatch.setattr(cli, 'FRICTION_RAW' if i else 'SCOUT_DIALOGUE_RAW', path, raising=False)
    return tmp_path


def run(monkeypatch, *args):
    monkeypatch.setattr(sys, 'argv', ['merge_dialogue_datasets.py', *args])
    return cli.main()


WRITE = ('--destination', 'blend', '--confirm-originals')
RAW = (*WRITE, '--no-pipeline')


def test_implicit_overwrite_refused(root, monkeypatch):
    before = snapshot(root)
    status = run(monkeypatch, '--no-pipeline')
    assert snapshot(root) == before
    assert status != 0


def test_preview_and_repeat(root, monkeypatch, capsys):
    before = snapshot(root)
    assert run(monkeypatch, '--dry-run', '--no-pipeline') == 0
    assert snapshot(root) == before
    assert run(monkeypatch, *RAW) == 0
    dest = root / 'blend'
    raw = hf.load_from_disk(dest / 'raw')
    assert {s: len(rows) for s, rows in raw.items()} == {'train': 2, 'validation': 1, 'test': 1}
    assert set(raw['train']['text']) == {'scout_dialoguetrain', 'scout_dialogue_frictiontrain'}
    assert not (dest / 'tokenized').exists()
    assert 'raw-only' in capsys.readouterr().out
    after = snapshot(root)
    assert all(after[k] == v for k, v in before.items())
    assert run(monkeypatch, *RAW) == 0
    assert run(monkeypatch, *RAW, '--seed', '43') != 0
    assert snapshot(root) == after


@pytest.fixture
def merge(root, monkeypatch):
    from corpus import dialogue_merge as module
    tokenizer = SimpleNamespace(backend_tokenizer=SimpleNamespace(to_str=lambda: 'fixture-v1'),
                                encode=lambda text, add_special_tokens: list(text.encode()))
    monkeypatch.setattr(module, 'local_tokenizer', lambda: tokenizer)
    return module


def test_pipeline(root, merge, monkeypatch):
    assert run(monkeypatch, '--dry-run', '--destination', 'blend') == 0
    assert not (root / 'blend').exists()
    assert run(monkeypatch, *WRITE) == 0
    data = DatasetRepository().get_dataset('blend')
    for split in ('train', 'validation', 'test'):
        texts = list(data.get_raw(split)['text'])
        assert list(data.get_normalized(split)['chunk']) == texts
        assert list(data.get_tokenized(split)['tokens']) == [list(t.encode()) for t in texts]
    records = [json.loads(line) for line in (root / 'blend/rows.jsonl').read_text().splitlines()]
    assert len(records) == 4 and {r['id'] for r in records} == {0, 1}
    assert all(set(r['digests']) == {'raw', 'normalized', 'tokenized'} for r in records)
    assert run(monkeypatch, *WRITE) == 0
    assert run(monkeypatch, *RAW) != 0
    merge.local_tokenizer().backend_tokenizer.to_str = lambda: 'fixture-v2'
    assert run(monkeypatch, *WRITE) != 0


@pytest.mark.parametrize('stage', ['raw', 'normalized', 'tokenized'])
def test_interrupted_stage_retry(root, merge, stage, monkeypatch):
    before = snapshot(root)
    writer = merge.write_splits
    seen = []
    def interrupt(path, *args):
        writer(path, *args)
        seen.append(path.name)
        if path.name == stage:
            raise OSError('save interrupted')
    with monkeypatch.context() as patch:
        patch.setattr(merge, 'write_splits', interrupt)
        assert run(patch, *WRITE) != 0
    assert stage in seen and snapshot(root) == before and not (root / 'blend').exists()
    assert not list(root.glob('.blend-*'))
    assert run(monkeypatch, *WRITE) == 0


@pytest.mark.parametrize('name', ['scout_dialogue', '../blend', 'missing', 'blend'])
def test_invalid_destination(root, name, monkeypatch):
    if name == 'blend':
        (root / 'blend').symlink_to(root / 'scout_dialogue')
    before = snapshot(root)
    assert run(monkeypatch, '--destination', name, '--confirm-originals', '--no-pipeline') != 0
    assert run(monkeypatch, '--destination', name, '--dry-run', '--no-pipeline') != 0
    assert snapshot(root) == before


def test_no_confirmation_or_known_merge(root, monkeypatch):
    assert run(monkeypatch, '--destination', 'blend', '--no-pipeline') != 0
    (root / 'scout_dialogue/manifest.json').touch()
    assert run(monkeypatch, *RAW) != 0
    assert not (root / 'blend').exists()


@pytest.mark.parametrize('damage', ['extra', 'damaged', 'absent', 'evidence', 'source'])
def test_no_repair_in_place(root, merge, damage, monkeypatch):
    assert run(monkeypatch, *WRITE) == 0
    dest = root / 'blend'
    if damage == 'extra':
        (dest / 'tokenized/extra').touch()
    elif damage == 'damaged':
        next((dest / 'normalized/train').glob('*.arrow')).write_bytes(b'bad')
    elif damage == 'absent':
        (dest / 'tokenized').rename(root / 'old')
    elif damage == 'evidence':
        (dest / 'rows.jsonl').write_text('')
    else:
        (root / 'scout_dialogue/raw').rename(root / 'old')
        hf.Dataset.from_list([{'text': 'changed'}]).save_to_disk(root / 'scout_dialogue/raw')
    before = snapshot(root)
    assert run(monkeypatch, *WRITE) != 0
    assert snapshot(root) == before


def test_race_and_source_drift(root, merge, monkeypatch):
    writer = merge.write_splits
    def compete(path, *args):
        writer(path, *args)
        (root / 'blend').mkdir()
        (root / 'blend/winner').write_text('keep')
    with monkeypatch.context() as patch:
        patch.setattr(merge, 'write_splits', compete)
        assert run(patch, *RAW) != 0
    assert (root / 'blend/winner').read_text() == 'keep'
    def drift(path, *args):
        writer(path, *args)
        (root / 'scout_dialogue/raw').rename(root / 'old')
        hf.Dataset.from_list([{'text': 'changed'}]).save_to_disk(root / 'scout_dialogue/raw')
    monkeypatch.setattr(merge, 'write_splits', drift)
    assert run(monkeypatch, '--destination', 'other', '--confirm-originals', '--no-pipeline') != 0
    assert (root / 'old').exists() and not (root / 'other').exists()


def test_no_filter_drift(root, merge, monkeypatch):
    monkeypatch.setattr(merge.ScoutDialogueNormalizer, 'filter', lambda self, row: False)
    assert run(monkeypatch, *WRITE) != 0
    assert not (root / 'blend').exists()


def test_local_only(root, monkeypatch):
    from transformers import AutoTokenizer
    calls = []
    def missing(*args, **kwargs):
        calls.append(kwargs.get('local_files_only'))
        raise OSError('not cached')
    monkeypatch.setattr(AutoTokenizer, 'from_pretrained', missing)
    assert run(monkeypatch, *WRITE) != 0
    assert calls == [True] and not (root / 'blend').exists()


def test_named_community_round_trip(root, merge, monkeypatch):
    text = '[Rae] Has anyone seen Sol?\n[Sol] Right here.\n[Sol] Scout, are you there?\n[Scout] Yes.\n</s>'
    raw = root / 'scout_dialogue/raw'
    raw.rename(root / 'prior')
    hf.Dataset.from_list([{'text': text}]).save_to_disk(raw)
    assert run(monkeypatch, *WRITE) == 0
    data = DatasetRepository().get_dataset('blend')
    index = list(data.get_raw()['text']).index(text)
    assert data.get_normalized()[index]['chunk'] == text
    assert bytes(data.get_tokenized()[index]['tokens']).decode() == text


def test_linked_source_and_extra_stage(root, monkeypatch):
    raw = root / 'scout_dialogue/raw'
    linked = raw / 'link'
    linked.symlink_to(root / 'datasets.json')
    assert run(monkeypatch, *RAW) != 0
    linked.unlink()
    assert run(monkeypatch, *RAW) == 0
    (root / 'blend/normalized').mkdir()
    assert run(monkeypatch, *RAW) != 0


def test_token_write_bounds_and_reordering(root, merge, monkeypatch):
    writer = merge.write_splits
    observed = []
    def swap(path, splits, *args):
        if path.name == 'tokenized':
            splits['train'] = reversed(list(splits['train']))
        peaks = writer(path, splits, *args)
        if path.name == 'tokenized':
            observed.append(peaks.max_records)
        return peaks
    monkeypatch.setattr(merge, 'write_splits', swap)
    assert run(monkeypatch, *WRITE) != 0
    assert observed == [1] and not (root / 'blend').exists()
