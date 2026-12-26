"""#23: exercise real setup with disposable CPU checkpoints and no external I/O."""
from hashlib import sha256
import sys

import datasets
import pytest
import torch
from pydantic import ValidationError

import config
from routes import training as web
from scripts import voice_calibration_train as calibration
from tests.test_phase_training import tiny, run, read, prepare_fixture
from train import publication, train
from train.foundation import strict_model


def inventory(root):
    return {str(p.relative_to(root)): sha256(p.read_bytes()).digest() if p.is_file() else None
            for p in root.rglob('*')}


def forbidden(*args, **kwargs):
    pytest.fail('unexpected side effect before admission')


def forbid_training(mp):
    for name in ('build_log_path', 'DatasetRepository', 'AdamW', 'save_checkpoint'):
        mp.setattr(train, name, forbidden)
    mp.setattr(publication, 'publish', forbidden)


@pytest.mark.parametrize('mode', ['fresh', 'resume', 'reset', 'legacy'])
def test_phase_zero_flags(tiny, tmp_path, monkeypatch, mode):
    if mode == 'legacy':
        model = train.ScoutModel(tiny.vocab_size, config.MODEL_TINYSTORIES)
        torch.save(dict(model=model.state_dict(), step=1, config={'phase': 0}), tmp_path / 'latest.pt')
    elif mode != 'fresh':
        run(2, warmup_steps=1)
    before = inventory(tmp_path)
    forbid_training(monkeypatch)
    monkeypatch.setattr(train, 'load_fresh_model', forbidden)
    for modules, core in (([0], False), ([], True), ([0], True), ([1], False), ([-1], False)):
        with pytest.raises(ValueError, match='Phase 0.*disable'):
            run(3, reset=mode in ('reset', 'legacy'), freeze_modules=modules, freeze_language_core=core)
        assert before == inventory(tmp_path)


def test_default_api_save_resume_reset_and_error(tiny, tmp_path, monkeypatch):
    monkeypatch.setattr(web, 'training_manager', web.TrainingJobManager())
    monkeypatch.setitem(web._MODEL_CONFIGS, 'tinystories', config.MODEL_TINYSTORIES)
    assert web.StartTrainingRequest().freeze_modules is None
    with pytest.raises(ValidationError):
        web.StartTrainingRequest(freeze_modules=None)
    for steps, reset, modules in [(2, True, []), (3, False, []), (1, True, []), (2, True, [0])]:
        before = inventory(tmp_path)
        req = web.StartTrainingRequest(max_steps=steps, batch_size=1, warmup_steps=1,
                                      reset_optimizer=reset, freeze_modules=modules)
        assert web.start_training(req) == {'status': 'started'}
        web.training_manager.job.join(30)
        status = web.training_status()
        assert status['completed'] and not status['running']
        if modules:
            assert 'Phase 0' in status['error'] and before == inventory(tmp_path)
        else:
            assert not status['error'] and read(tmp_path / 'latest.pt')['step'] == steps


def cli(mp, *flags):
    mp.setattr(sys, 'argv', ['calibration', '--regex-only', '--steps', '8', '--lr', '0.002', *flags])
    calibration.main()


@pytest.mark.parametrize('state,reason', [('empty', 'Phase 1'), ('ordinary', 'Phase 1'),
    ('prepared', '--activate'), ('interrupted', 'interrupted'), ('corrupt', 'restore'),
    ('ambiguous', 'baselines')])
def test_calibration_refusal(tiny, tmp_path, monkeypatch, capsys, state, reason):
    latest = tmp_path / 'latest.pt'
    if state in ('ordinary', 'prepared', 'ambiguous'):
        run(2, warmup_steps=1)
    if state == 'prepared':
        publication.prepare(tmp_path, tiny)
    elif state == 'interrupted':
        (tmp_path / publication.MARKER).touch()
    elif state == 'corrupt':
        prepare_fixture(tiny, tmp_path)
        (tmp_path / 'phase0_reference.pt').write_bytes(b'broken')
    elif state == 'ambiguous':
        saved = read(latest)
        saved['config']['frozen_modules'] = [0]
        torch.save(saved, latest)
    before = inventory(tmp_path)
    forbid_training(monkeypatch)
    monkeypatch.setattr(datasets, 'load_from_disk', forbidden)
    for name in ('load_score_cache', 'save_score_cache', 'score_corpus', 'prepare_dataset'):
        monkeypatch.setattr(calibration, name, forbidden)
    with pytest.raises(SystemExit) as exc:
        cli(monkeypatch)
    assert exc.value.code and reason in capsys.readouterr().err
    with pytest.raises((RuntimeError, ValueError), match=reason):
        calibration.run_calibration_training('fixture', 3, .002)
    if state not in ('empty', 'ordinary'):
        with pytest.raises((RuntimeError, ValueError), match=reason):
            run(2, reset=True, freeze_modules=[1])
    assert inventory(tmp_path) == before


def stub_scoring(mp, root):
    mp.setattr(calibration, 'SCORES_CACHE', root / 'scores.json')
    from types import SimpleNamespace
    from corpus.models import dataset as library
    from corpus.dataset_repository import DatasetRepository
    project = root.with_name(root.name + '-calibration')
    data = project / 'data/datasets'
    data.mkdir(parents=True)
    mp.setattr(calibration, 'PROJECT_ROOT', project)
    mp.setattr(library.Dataset, '_root', data)
    mp.setattr(DatasetRepository, '_dataset_file', data / 'datasets.json')
    tokenizer = SimpleNamespace(encode=lambda text, **kw: list(text.encode()))
    mp.setattr(library, 'load_tokenizer', lambda: tokenizer)
    datasets.Dataset.from_dict({'text': ['[Scout] I wonder.']}).save_to_disk(
        data / 'tinystories_dialogue/raw/train')
    mp.setattr(calibration, 'filter_corpus', lambda *a, **kw: datasets.Dataset.from_dict({'text': ['example'] * 50}))


def test_dry_run_scores_without_checkpoint(tiny, tmp_path, monkeypatch):
    stub_scoring(monkeypatch, tmp_path)
    monkeypatch.setattr(calibration, 'prepare_dataset', forbidden)
    monkeypatch.setattr(train, 'load_tokenizer', forbidden)
    cli(monkeypatch, '--dry-run')
    assert list(inventory(tmp_path)) == ['scores.json']
    monkeypatch.setattr(calibration, 'score_dialogue', forbidden)
    cli(monkeypatch, '--dry-run')


def test_late_phase_change(tiny, tmp_path, monkeypatch, capsys):
    prepare_fixture(tiny, tmp_path)
    stub_scoring(monkeypatch, tmp_path)
    other = tmp_path / 'ordinary'
    other.mkdir()
    before = {}

    prepare = calibration.prepare_dataset

    def switch(*args, **kwargs):
        name = prepare(*args, **kwargs)
        monkeypatch.setattr(config, 'CHECKPOINT_DIR', other)
        before.update(inventory(tmp_path))
        forbid_training(monkeypatch)
        return name

    monkeypatch.setattr(calibration, 'prepare_dataset', switch)
    with pytest.raises(SystemExit) as exc:
        cli(monkeypatch)
    assert exc.value.code and 'Phase 1' in capsys.readouterr().err
    assert before and before == inventory(tmp_path)


def test_short_schedule_still_rejected(tiny, tmp_path):
    prepare_fixture(tiny, tmp_path)
    with pytest.raises(RuntimeError, match='invalid schedule warmup_steps'):
        calibration.run_calibration_training('fixture', 3, .002)


def test_calibration_start_and_later(tiny, tmp_path, monkeypatch):
    latest = prepare_fixture(tiny, tmp_path)
    stub_scoring(monkeypatch, tmp_path)
    monkeypatch.setattr(config, 'BATCH_SIZE', 1)
    for caller in ('cli', 'direct', 'explicit', 'automatic'):
        before = dict(strict_model(read(latest), tiny, 1).named_parameters())
        if caller == 'cli':
            cli(monkeypatch)
        elif caller == 'direct':
            calibration.run_calibration_training('fixture', 8, .002)
        else:
            run(8, reset=True, freeze_modules=[0] if caller == 'explicit' else [],
                freeze_language_core=caller == 'explicit', warmup_steps=1)
        saved = read(latest)
        assert saved['step'] == 8
        after = dict(strict_model(saved, tiny, 1).named_parameters())
        changed = {k for k in before if not torch.equal(before[k], after[k])}
        assert changed and all(k.startswith('expert_modules.1.') for k in changed)
    before = inventory(tmp_path)
    forbid_training(monkeypatch)
    for modules in ([1], [0, 1], [2], [False]):
        with pytest.raises(ValueError, match='Phase 1'):
            run(3, reset=True, freeze_modules=modules)
    assert before == inventory(tmp_path)
