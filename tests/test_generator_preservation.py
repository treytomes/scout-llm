"""#34: disposable local files and offline generator doubles only."""
import json
import sys
from unittest.mock import Mock

import datasets as hf
import pytest

from tests.test_ollama_generators import generator, NORMALIZED, bind_fixture

pytestmark = pytest.mark.parametrize('generator', ['scout', 'friction'], indirect=True)


def inventory(root):
    return {str(p.relative_to(root)): (p.readlink() if p.is_symlink() else
            p.read_bytes() if p.is_file() else None) for p in root.rglob('*')}


def rejected(g, root, capsys):
    before = inventory(root)
    g.save_dataset = Mock(wraps=g.save_dataset)
    g.register_dataset = Mock(wraps=g.register_dataset)
    with pytest.raises(SystemExit) as error:
        g.main()
    assert error.value.code != 0
    message = capsys.readouterr().err
    assert 'private-row' not in message and str(root) in message
    g.OllamaClient.return_value.chat.assert_not_called()
    g.save_dataset.assert_not_called()
    g.register_dataset.assert_not_called()
    assert inventory(root) == before


@pytest.mark.parametrize('text', [b'{broken', b'\xff', b'[]', b'{"other":1}', b'{" ":{}}',
    b'{"other":{},"other":{}}', b'{"other":{"nested":{"a":1,"a":2}}}',
    b'{"other":{"n":NaN}}', b'{"other":{"n":1e999}}', b'{"NAME":{}}',
    b'{"NAME":{"normalizer":"ScoutDialogueNormalizer","local_path":"private-row"}}'])
def test_registry_rejected_before_generation(generator, text, tmp_path, capsys):
    generator.DATASETS_JSON.write_bytes(text.replace(b'NAME', generator.DATASET_NAME.encode()))
    rejected(generator, tmp_path, capsys)


@pytest.mark.parametrize('case', ['load', 'iteration', 'raw-link', 'registry-link', 'registry-io',
                                  'bad-dir', 'holdout', 'extra', 'blank', 'wrong-type', 'no-train',
                                  'normalized', 'tokenized', '.generation', 'manifest.json', 'rows.jsonl'])
def test_unusable_prior(generator, case, tmp_path, monkeypatch, capsys):
    raw = generator.OUTPUT_DIR
    train = hf.Dataset.from_dict({'text': ['private-row']})
    def fault(*args, **kwargs):
        raise OSError('private-row')
    if case in ('load', 'iteration'):
        train.save_to_disk(raw)
        if case == 'load':
            monkeypatch.setattr(hf, 'load_from_disk', fault)
        else:
            def partial(self):
                yield {'text': 'private-row'}
                fault()
            monkeypatch.setattr(hf.Dataset, '__iter__', partial)
    elif case.endswith('-link'):
        (raw if case == 'raw-link' else generator.DATASETS_JSON).symlink_to(tmp_path / 'missing')
    elif case == 'registry-io':
        generator.DATASETS_JSON.mkdir()
    elif case == 'bad-dir':
        raw.mkdir()
        (raw / 'original').write_text('private-row')
    elif case == 'holdout':
        hf.DatasetDict(train=train, validation=train).save_to_disk(raw)
    elif case == 'no-train':
        hf.DatasetDict(test=train).save_to_disk(raw)
    elif case == 'extra':
        train.add_column('id', [1]).save_to_disk(raw)
    elif case in ('blank', 'wrong-type'):
        hf.Dataset.from_dict({'text': ['  ' if case == 'blank' else 7]}).save_to_disk(raw)
    else:
        (tmp_path / case).mkdir()
    rejected(generator, tmp_path, capsys)


@pytest.mark.parametrize('layout', ['first', 'single', 'empty', 'complete'])
def test_create_or_resume(generator, layout):
    g = generator
    prior = {'text': 'earlier without EOS'}
    rows = [prior, prior] if layout == 'complete' else [prior] if layout == 'single' else []
    if layout != 'first':
        hf.Dataset.from_dict({'text': [r['text'] for r in rows]},
                             features=hf.Features({'text': hf.Value('string')})).save_to_disk(g.OUTPUT_DIR, num_shards=1)
    if rows:
        bind_fixture(g, rows)
    if layout != 'first':
        g.DATASETS_JSON.write_text('{"other":{}}')
    g.main()
    assert g.load_existing(g.OUTPUT_DIR) == rows + [{'text': NORMALIZED}] * (2 - len(rows))
    assert g.OllamaClient.return_value.chat.call_count == 2 - len(rows)
    registry = json.loads(g.DATASETS_JSON.read_text())
    assert registry[g.DATASET_NAME]['normalizer'] == 'ScoutDialogueNormalizer'
    if layout != 'first':
        assert registry['other'] == {}


def test_compatible_metadata_untouched(generator):
    g = generator
    original = json.dumps({g.DATASET_NAME: {'normalizer': 'ScoutDialogueNormalizer', 'local_path': '',
                                            'hf_path': None, 'custom': ['keep']}})
    g.DATASETS_JSON.write_text(original)
    g.main()
    assert g.DATASETS_JSON.read_text() == original


def test_complete_still_checks_registry(generator, tmp_path, capsys):
    hf.Dataset.from_dict({'text': ['first', 'second']}).save_to_disk(generator.OUTPUT_DIR)
    generator.DATASETS_JSON.write_text('{broken')
    rejected(generator, tmp_path, capsys)


@pytest.mark.parametrize('mode', ['partial', 'reordered'])
def test_verify_staging(generator, mode, tmp_path, monkeypatch):
    g = generator
    hf.Dataset.from_dict({'text': ['prior']}).save_to_disk(g.OUTPUT_DIR)
    bind_fixture(g, [{'text': 'prior'}])
    before = inventory(tmp_path)
    original = hf.DatasetDict.save_to_disk
    def bad_save(ds, path, **kwargs):
        if mode == 'reordered':
            ds['train'] = ds['train'].select([1, 0])
        original(ds, path, **kwargs)
        if mode == 'partial':
            raise OSError('interrupted')
    monkeypatch.setattr(hf.DatasetDict, 'save_to_disk', bad_save)
    with pytest.raises(SystemExit):
        g.main()
    assert inventory(tmp_path) == before


@pytest.mark.parametrize('target', ['raw','registry'])
def test_drift_during_generation(generator, target):
    g = generator
    def change(*args):
        if target == 'raw':
            hf.Dataset.from_dict({'text': ['other writer']}).save_to_disk(g.OUTPUT_DIR)
        else:
            g.DATASETS_JSON.write_text('{"changed":{}}')
        return NORMALIZED
    g.OllamaClient.return_value.chat.side_effect = change
    sys.argv[-3] = '1'
    with pytest.raises(SystemExit):
        g.main()
    if target == 'raw':
        assert g.load_existing(g.OUTPUT_DIR) == [{'text': 'other writer'}]
        assert not g.DATASETS_JSON.exists()
    else:
        assert not g.OUTPUT_DIR.exists() and g.DATASETS_JSON.read_text() == '{"changed":{}}'


def test_registration_retry_without_regeneration(generator, monkeypatch, capsys):
    import os
    g = generator
    g.DATASETS_JSON.write_text('{"other":{}}')
    with monkeypatch.context() as patch:
        original = os.replace
        def refuse(src, dst, *args, **kwargs):
            if str(dst) == str(g.DATASETS_JSON):
                raise OSError('fixture')
            return original(src, dst, *args, **kwargs)
        patch.setattr(os, 'replace', refuse)
        with pytest.raises(SystemExit):
            g.main()
    assert 'checkpoint' in capsys.readouterr().err.lower()
    assert g.DATASETS_JSON.read_text() == '{"other":{}}'
    assert len(g.load_existing(g.OUTPUT_DIR)) == 2
    g.main()
    assert g.OllamaClient.return_value.chat.call_count == 2
    assert json.loads(g.DATASETS_JSON.read_text())['other'] == {}


@pytest.mark.parametrize('target', ['raw', 'registry'])
def test_change_while_staging(generator, target, monkeypatch):
    g = generator
    g.save_dataset([{'text': 'old'}], g.OUTPUT_DIR)
    bind_fixture(g, [{'text': 'old'}])
    before = inventory(g.OUTPUT_DIR)
    g.DATASETS_JSON.write_text('{}')
    original = hf.DatasetDict.save_to_disk
    def changed(ds, path, **kwargs):
        original(ds, path, **kwargs)
        if target == 'raw':
            (g.OUTPUT_DIR / 'changed').write_bytes(b'keep')
        else:
            g.DATASETS_JSON.write_text('{"new":{}}')
    monkeypatch.setattr(hf.DatasetDict, 'save_to_disk', changed)
    with pytest.raises(SystemExit):
        g.main()
    if target == 'raw':
        before['changed'] = b'keep'
    assert inventory(g.OUTPUT_DIR) == before
    assert json.loads(g.DATASETS_JSON.read_text()) == ({'new': {}} if target == 'registry' else {})


def test_registry_change_after_save(generator, monkeypatch, capsys):
    g = generator
    original = g.save_dataset
    def changed(*args, **kwargs):
        original(*args, **kwargs)
        g.DATASETS_JSON.write_text('{"new":{}}')
    monkeypatch.setattr(g, 'save_dataset', changed)
    with pytest.raises(SystemExit):
        g.main()
    assert 'checkpoint saved' in capsys.readouterr().err.lower()
    assert g.DATASETS_JSON.read_text() == '{"new":{}}'
    assert len(g.load_existing(g.OUTPUT_DIR)) == 2
    g.main()
    assert g.OllamaClient.return_value.chat.call_count == 2
    assert json.loads(g.DATASETS_JSON.read_text())['new'] == {}


def test_dry_run_bypasses_persistence(generator, tmp_path):
    g = generator
    g.DATASETS_JSON.write_bytes(b'not JSON')
    g.OUTPUT_DIR.mkdir()
    before = inventory(tmp_path)
    sys.argv.append('--dry-run')
    g.main()
    assert g.OllamaClient.return_value.chat.call_count == 2
    assert inventory(tmp_path) == before
