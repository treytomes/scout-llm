"""#61: offline calibration using only private temporary datasets and trainer doubles."""
from pathlib import Path
import json
import sys
from unittest.mock import Mock

import datasets as hf
import pytest

import config
from corpus import generations, preparation
from corpus.dataset_repository import DatasetRepository
from corpus.models import dataset as model
from corpus.local_files import tree_digest
from scripts import voice_calibration_train as cli
from train import train


NAME = 'voice_calibration'
NORMALIZER = 'TinyStoriesDialogueNormalizer'


class Tokenizer:
    def encode(self, text, add_special_tokens=False):
        assert not add_special_tokens
        return list(text.encode())


def rows(prefix='new', count=2):
    return hf.Dataset.from_dict({'text': [f'{prefix} {i}' for i in range(count)]})


@pytest.fixture
def root(tmp_path, monkeypatch):
    data = tmp_path / 'data/datasets'
    data.mkdir(parents=True)
    monkeypatch.setattr(cli, 'PROJECT_ROOT', tmp_path)
    monkeypatch.setattr(cli, 'SCORES_CACHE', tmp_path / 'scores.json')
    monkeypatch.setattr(config, 'CHECKPOINT_DIR', tmp_path / 'checkpoints')
    monkeypatch.setattr(config, 'DATASETS_PATH', data)
    monkeypatch.setattr(model.Dataset, '_root', data)
    monkeypatch.setattr(DatasetRepository, '_dataset_file', data / 'datasets.json')
    monkeypatch.setattr(DatasetRepository, '_DATASETS_PATH', data)
    monkeypatch.setattr(model, 'load_tokenizer', Tokenizer)
    monkeypatch.setattr(train, 'check_calibration_source', Mock())
    monkeypatch.setattr(train, 'run_training', Mock(return_value=iter(())))
    monkeypatch.setattr(cli, 'score_dialogue', Mock(return_value={'score': 9, 'provider': 'regex'}))
    monkeypatch.setattr(sys, 'argv', ['calibration', '--regex-only', '--top-pct', '1'])
    rows('original', 50).save_to_disk(data / 'tinystories_dialogue/raw/train')
    (data / 'datasets.json').write_text('{"other":{}}')
    return data


def test_registration_failure_never_replaces_raw(root):
    hf.DatasetDict(train=rows('old')).save_to_disk(root / NAME / 'raw')
    (root / 'datasets.json').write_text('{bad')
    before = tree_digest(root)
    with pytest.raises(ValueError):
        cli.prepare_dataset(rows())
    assert tree_digest(root) == before


@pytest.mark.parametrize('fault', ['registry', 'source', 'source-extra', 'wrong', 'alias', 'broken', 'extra-split', 'sealed'])
def test_before_scoring(root, fault):
    registry = root / 'datasets.json'
    source = root / 'tinystories_dialogue/raw/train'
    dest = root / NAME
    if fault == 'registry':
        registry.write_text('{broken')
    elif fault == 'wrong':
        registry.write_text(json.dumps({NAME: {'normalizer': 'ScoutDialogueNormalizer'}}))
    elif fault == 'alias':
        dest.symlink_to(root / 'tinystories_dialogue')
    elif fault.startswith('source'):
        source.rename(root / 'saved')
        if fault == 'source-extra':
            rows().add_column('id', [0, 1]).save_to_disk(source)
    elif fault == 'extra-split':
        hf.DatasetDict(train=rows(), test=rows()).save_to_disk(dest / 'raw')
    else:
        dest.mkdir()
        (dest / ('manifest.json' if fault == 'sealed' else 'raw')).write_text('bad')
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code and not cli.SCORES_CACHE.exists()
    cli.score_dialogue.assert_not_called()
    train.run_training.assert_not_called()


def test_minimum_and_cache(root):
    sys.argv[-1] = '0.5'
    cli.main()
    assert cli.SCORES_CACHE.exists() and not (root / NAME).exists()
    train.run_training.assert_not_called()


@pytest.mark.parametrize('bad', ['empty', 'blank', 'extra', 'integer'])
def test_direct_schema(root, bad):
    data = {'empty': rows(count=0), 'blank': hf.Dataset.from_dict({'text': [' ']}),
            'extra': rows().add_column('other', [1, 2]), 'integer': hf.Dataset.from_dict({'text': [1]})}[bad]
    before = tree_digest(root)
    with pytest.raises(ValueError):
        cli.prepare_dataset(data)
    assert tree_digest(root) == before


def test_success_and_regeneration(root):
    source = root / 'tinystories_dialogue'
    prior = tree_digest(source)
    cli.main()
    train.run_training.assert_called_once()
    assert train.run_training.call_args.kwargs['require_phase1']
    assert tree_digest(source) == prior
    registry = json.loads((root / 'datasets.json').read_text())
    assert registry['other'] == {} and registry[NAME]['normalizer'] == NORMALIZER
    ds = DatasetRepository().get_dataset(NAME)
    assert ds.readiness() == (True, True, True)
    old = tree_digest(ds.path)
    assert ds.get_raw()[0]['text'] == 'original 0'
    assert cli.prepare_dataset(rows()) == NAME
    assert ds.get_raw()[0]['text'] == ds.get_normalized()[0]['chunk'] == 'new 0'
    assert ds.get_tokenized()[0]['tokens'] == list(b'new 0')
    assert any(tree_digest(path) == old for path in root.glob('.history-*/voice_calibration'))
    record = preparation.latest(ds.path, NORMALIZER)
    assert record['state'] == 'complete' and record['operation'] == 'download'
    assert generations.committed(ds.path, NORMALIZER, record['job_id'])


@pytest.mark.parametrize('stage', ['raw', 'normalization', 'tokens', 'verification', 'exchange'])
def test_failed_refresh(root, monkeypatch, stage):
    cli.prepare_dataset(rows('old'))
    old = tree_digest(root / NAME)
    def fail(*args, **kwargs):
        raise OSError('private-sentinel')
    target, method = {'raw': (hf.DatasetDict, 'save_to_disk'), 'normalization': (model.Dataset, '_normalize'),
                      'tokens': (model.Dataset, '_tokenize'), 'verification': (model.Dataset, '_verify_encoding'),
                      'exchange': (generations, '_exchange')}[stage]
    monkeypatch.setattr(target, method, fail)
    with pytest.raises(SystemExit):
        cli.main()
    assert tree_digest(root / NAME) == old and cli.SCORES_CACHE.exists()
    assert preparation.latest(root / NAME, NORMALIZER)['state'] == 'failed'
    train.run_training.assert_not_called()


def test_registration_only_retries(root, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(model.Dataset, '_normalize', Mock(side_effect=OSError('failure')))
        with pytest.raises(ValueError):
            cli.prepare_dataset(rows())
    assert not (root / NAME).exists()
    assert NAME in json.loads((root / 'datasets.json').read_text())
    assert cli.prepare_dataset(rows()) == NAME


def test_register_failure(root, monkeypatch):
    import os
    before = tree_digest(root)
    monkeypatch.setattr(os, 'replace', Mock(side_effect=OSError('registry denied')))
    with pytest.raises(ValueError):
        cli.prepare_dataset(rows())
    assert tree_digest(root) == before


@pytest.mark.parametrize('when', ['score', 'stage'])
def test_source_drift(root, monkeypatch, when):
    source = root / 'tinystories_dialogue/raw/train'
    module, name = (cli, 'filter_corpus') if when == 'score' else (model.Dataset, '_verify_encoding')
    original = getattr(module, name)
    def changed(*args, **kwargs):
        result = original(*args, **kwargs)
        (source / 'drift').touch()
        return result
    monkeypatch.setattr(module, name, changed)
    with pytest.raises(SystemExit):
        cli.main()
    assert not (root / NAME).exists()
    train.run_training.assert_not_called()


def test_busy_and_delete(root, monkeypatch):
    original = model.Dataset._normalize
    seen = []
    def compete(self, normalizer):
        seen.append(preparation.latest(root / NAME, NORMALIZER))
        ds = DatasetRepository().get_dataset(NAME)
        for action in (ds.delete, lambda: cli.prepare_dataset(rows('other'))):
            with pytest.raises((ValueError, preparation.Busy)):
                action()
        return original(self, normalizer)
    monkeypatch.setattr(model.Dataset, '_normalize', compete)
    cli.prepare_dataset(rows())
    assert len(seen) == 1 and seen[0]['state'] == 'running'
    assert seen[0]['job_id'] == preparation.latest(root / NAME, NORMALIZER)['job_id']


def test_late_selection_change(root, monkeypatch):
    original = cli.prepare_dataset
    def replaced(*args, **kwargs):
        name = original(*args, **kwargs)
        original(rows('replacement'))
        return name
    monkeypatch.setattr(cli, 'prepare_dataset', replaced)
    with pytest.raises(SystemExit):
        cli.main()
    train.run_training.assert_not_called()
    assert DatasetRepository().get_dataset(NAME).get_raw()[0]['text'] == 'replacement 0'


def test_ambiguous_commit_never_trains(root, monkeypatch, capsys):
    original = preparation._record
    def fail_status(base, job_id, operation, state, error=None):
        if state == 'complete':
            raise OSError('private-status')
        return original(base, job_id, operation, state, error)
    with monkeypatch.context() as patch:
        patch.setattr(preparation, '_record', fail_status)
        with pytest.raises(SystemExit):
            cli.main()
    result = preparation.latest(root / NAME, NORMALIZER)
    assert result['state'] == 'complete'
    error = capsys.readouterr().err
    assert result['job_id'] in error and 'private-status' not in error
    train.run_training.assert_not_called()


def test_selection_pinned_at_trainer_acquisition(root):
    import fcntl
    seen = []
    def trainer(**kwargs):
        with preparation._sidecar(root / NAME).with_suffix('.selection').open('rb') as handle:
            with pytest.raises(BlockingIOError):
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        seen.append(DatasetRepository().get_dataset(NAME).get_tokenized()[0]['tokens'])
        yield {'step': 1}
    train.run_training.side_effect = trainer
    cli.main()
    assert seen == [list(b'original 0')]


@pytest.mark.parametrize('target', ['dataset', 'registry'])
def test_changed_destination(root, monkeypatch, target):
    cli.prepare_dataset(rows('old'))
    path = root / NAME
    raw = tree_digest(path / 'raw')
    original = cli.filter_corpus
    def drift(*args, **kwargs):
        result = original(*args, **kwargs)
        if target == 'dataset':
            (path / 'other').touch()
        else:
            (root / 'datasets.json').write_text('{}')
        return result
    monkeypatch.setattr(cli, 'filter_corpus', drift)
    with pytest.raises(SystemExit):
        cli.main()
    assert tree_digest(path / 'raw') == raw
    train.run_training.assert_not_called()


def test_changed_trainer_root(root, monkeypatch):
    original = cli.prepare_dataset
    def redirect(*args, **kwargs):
        result = original(*args, **kwargs)
        monkeypatch.setattr(model.Dataset, '_root', root / 'different')
        return result
    monkeypatch.setattr(cli, 'prepare_dataset', redirect)
    with pytest.raises(SystemExit):
        cli.main()
    train.run_training.assert_not_called()
