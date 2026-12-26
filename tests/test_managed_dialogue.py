"""#62: both generators with real local HF storage and no inference."""
import json
import sys
from types import SimpleNamespace

import datasets as hf
import pytest

import config
from corpus import generations, preparation
from corpus.dataset_repository import DatasetRepository
from corpus.local_files import tree_digest
from corpus.models import dataset as library
from routes import datasets as api
from tests.test_ollama_generators import generator, NORMALIZED, DIALOGUE, bind_fixture

pytestmark = pytest.mark.parametrize('generator', ['scout', 'friction'], indirect=True)
NORMALIZER = 'ScoutDialogueNormalizer'
TEXT = '[A] Hi\n[B] Look\n[B] Still here?\n[Scout] Yes.\n</s>'


def target(count):
    sys.argv[sys.argv.index('-n') + 1] = str(count)


def original(stage):
    hf.DatasetDict(train=hf.Dataset.from_dict({'text': [TEXT, TEXT]})).save_to_disk(stage / 'raw')
    hf.DatasetDict(train=hf.Dataset.from_dict({'source': ['scout_dialogue'] * 2,
                                               'chunk': [TEXT, TEXT]})).save_to_disk(stage / 'normalized')


@pytest.fixture
def managed(generator, tmp_path, monkeypatch):
    name = generator.DATASET_NAME
    path = tmp_path / name
    generator.OUTPUT_DIR = path / 'raw'
    generator.DATASETS_JSON.write_text(json.dumps({name: {'normalizer': NORMALIZER}, 'other': {}}))
    monkeypatch.setattr(config, 'DATASETS_PATH', tmp_path)
    monkeypatch.setattr(DatasetRepository, '_dataset_file', generator.DATASETS_JSON)
    monkeypatch.setattr(DatasetRepository, '_DATASETS_PATH', tmp_path)
    monkeypatch.setattr(library.Dataset, '_root', tmp_path)
    monkeypatch.setattr(library, 'load_tokenizer', lambda: SimpleNamespace(
        encode=lambda text, add_special_tokens: list(text.encode())))
    def bound(stage):
        original(stage)
        bind_fixture(generator, [{'text': TEXT}] * 2, stage / 'raw')
    generations.publish(path, NORMALIZER, 'download', 'parent', bound)
    target(3)
    return path


def record(path):
    return json.loads(next((path / '.generation').iterdir()).read_text())


@pytest.mark.parametrize('prepared', [False, True])
def test_grow_resume_reprepare(generator, managed, prepared):
    ds = DatasetRepository().get_dataset(managed.name)
    if prepared:
        ds.tokenize()
    old = tree_digest(managed)
    parent = record(managed)['job_id']
    prior_registry = generator.DATASETS_JSON.read_bytes()
    generator.main()
    assert ds.readiness() == (True, False, False)
    assert not (managed / 'normalized').exists() and not (managed / 'tokenized').exists()
    assert list(ds.get_raw()['text']) == [TEXT, TEXT, NORMALIZED]
    assert generator.DATASETS_JSON.read_bytes() == prior_registry
    assert any(tree_digest(v) == old for v in managed.parent.glob('.history-*/' + managed.name))
    status = api.dataset_status(managed.name)
    assert status == api.dataset_progress(managed.name)
    assert status.operation == 'append' and status.complete and not status.downloading
    assert record(managed)['parent_id'] == parent and status.job_id == record(managed)['job_id']
    generator.main()
    assert generator.OllamaClient.return_value.chat.call_count == 1
    assert record(managed)['job_id'] == status.job_id
    DatasetRepository().normalize_dataset(managed.name)
    ds.tokenize()
    assert ds.readiness() == (True, True, True)
    assert [bytes(r['tokens']).decode() for r in ds.token_reader()('train')] == [TEXT, TEXT, NORMALIZED]


@pytest.mark.parametrize('count,versions', [(12, 1), (13, 2)])
def test_checkpoint_count(generator, managed, count, versions):
    target(count)
    generator.main()
    assert len(list(managed.parent.glob('.history-*/' + managed.name))) == versions
    assert list(hf.load_from_disk(managed / 'raw')['train']['text']) == [TEXT, TEXT] + [NORMALIZED] * (count - 2)
    assert generator.OllamaClient.return_value.chat.call_count == count - 2


@pytest.mark.parametrize('mode', ['dry', 'failed', 'complete'])
def test_no_growth(generator, managed, mode):
    before = tree_digest(managed)
    if mode == 'dry':
        sys.argv.append('--dry-run')
    elif mode == 'failed':
        generator.OllamaClient.return_value.chat.return_value = ''
    else:
        target(2)
    generator.main()
    assert tree_digest(managed) == before
    assert not list(managed.parent.glob('.history-*/' + managed.name))
    assert generator.OllamaClient.return_value.chat.call_count == {'dry': 3, 'failed': 1, 'complete': 0}[mode]


@pytest.mark.parametrize('case', ['unregistered', 'malformed', 'extra', 'missing', 'alias', 'sealed', 'legacy'])
def test_invalid_before_inference(generator, managed, case):
    if case == 'unregistered':
        generator.DATASETS_JSON.write_text('{}')
    elif case == 'malformed':
        generator.DATASETS_JSON.write_text('{')
    elif case == 'extra':
        (managed / 'tokenized').mkdir()
    elif case == 'missing':
        (managed / 'normalized').rename(managed.parent / 'old')
    elif case == 'alias':
        link = managed.parent / 'alias'
        link.symlink_to(managed)
        generator.OUTPUT_DIR = link / 'raw'
    elif case == 'sealed':
        (managed / 'rows.jsonl').touch()
    else:
        (managed / '.generation').rename(managed.parent / 'old')
    before = tree_digest(managed)
    with pytest.raises(SystemExit):
        generator.main()
    generator.OllamaClient.return_value.chat.assert_not_called()
    assert tree_digest(managed) == before


@pytest.mark.parametrize('conflict', ['replace', 'delete', 'registry'])
def test_drift_during_model_call(generator, managed, conflict):
    def intervene(*args):
        if conflict == 'replace':
            DatasetRepository().normalize_dataset(managed.name)
        elif conflict == 'delete':
            api.delete_dataset(managed.name)
        else:
            generator.DATASETS_JSON.write_text('{}')
        return DIALOGUE
    generator.OllamaClient.return_value.chat.side_effect = intervene
    with pytest.raises(SystemExit):
        generator.main()
    assert generator.OllamaClient.return_value.chat.call_count == 1
    if conflict == 'delete':
        assert not managed.exists()
    else:
        assert len(hf.load_from_disk(managed / 'raw')['train']) == 2


@pytest.mark.parametrize('fault', ['order', 'write', 'exchange'])
def test_failure_retains_parent(generator, managed, monkeypatch, fault):
    before = tree_digest(managed)
    save = hf.DatasetDict.save_to_disk
    def broken(ds, path, **kw):
        if fault == 'order':
            ds['train'] = ds['train'].select([2, 1, 0])
        save(ds, path, **kw)
        if fault == 'write':
            raise OSError('failed save')
    if fault == 'exchange':
        monkeypatch.setattr(generations, '_exchange', lambda *a: (_ for _ in ()).throw(OSError()))
    else:
        monkeypatch.setattr(hf.DatasetDict, 'save_to_disk', broken)
    with pytest.raises(SystemExit):
        generator.main()
    assert tree_digest(managed) == before
    assert preparation.latest(managed, NORMALIZER)['state'] == 'failed'


def test_conflicting_owner(generator, managed):
    with pytest.raises(SystemExit):
        lease = preparation.reserve(managed, NORMALIZER, 'normalize', lambda: None)
        try:
            generator.main()
        finally:
            lease.finish(False)
    assert preparation.latest(managed, NORMALIZER)['job_id'] == lease.job_id
    assert record(managed)['job_id'] == 'parent'


def test_lost_success_record(generator, managed, monkeypatch, capsys):
    save = preparation._record
    def fail(base, job_id, op, state, error=None):
        if state == 'complete':
            raise OSError('lost response')
        return save(base, job_id, op, state, error)
    with monkeypatch.context() as patch:
        patch.setattr(preparation, '_record', fail)
        generator.main()
    job = preparation.latest(managed, NORMALIZER)
    assert job['state'] == 'complete' and job['job_id'] in capsys.readouterr().out
    generator.main()
    assert generator.OllamaClient.return_value.chat.call_count == 1
    assert record(managed)['job_id'] == job['job_id']


def test_missing_managed_slot_retries_after_preparation(generator, managed):
    path = managed / 'raw/generator-provenance.json'
    old = json.loads(path.read_text())['bindings']
    chat = generator.OllamaClient.return_value.chat
    chat.side_effect = [DIALOGUE, '', DIALOGUE, DIALOGUE]
    target(5)
    generator.main()
    first = json.loads(path.read_text())['bindings']
    assert first[:2] == old and len(first) == 4
    repo = DatasetRepository()
    repo.normalize_dataset(managed.name)
    repo.get_dataset(managed.name).tokenize()
    assert json.loads(path.read_text())['bindings'] == first
    generator.main()
    assert chat.call_count == 4 and chat.call_args_list[3] == chat.call_args_list[1]
    final = json.loads(path.read_text())['bindings']
    assert len(final) == 5 and final[:4] == first
    assert repo.get_dataset(managed.name).readiness() == (True, False, False)
    before = tree_digest(managed)
    generator.main()
    assert chat.call_count == 4 and tree_digest(managed) == before
