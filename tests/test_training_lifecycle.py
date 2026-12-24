"""#26: real routing and threads; all model work is synthetic or stubbed."""
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event
import logging

import pytest
from fastapi import HTTPException
from pydantic import ValidationError
from typer.testing import CliRunner

import cli
import config
from routes import training as web
from train import training_job_manager as managers
from train.training_job import TrainingJob
from tests.test_phase_training import tiny, train


@pytest.fixture
def manager(tmp_path, monkeypatch):
    monkeypatch.setattr(config, 'CHECKPOINT_DIR', tmp_path)
    monkeypatch.setattr(config, 'TRAINING_LOG_DIR', tmp_path)
    monkeypatch.setattr(web, 'training_manager', web.TrainingJobManager())
    return web.training_manager


def start(name='first', steps=3):
    return web.start_training(web.StartTrainingRequest(dataset_name=name, max_steps=steps,
                                                       batch_size=1, warmup_steps=1))


def conflict(call):
    with pytest.raises(HTTPException) as exc:
        call()
    assert exc.value.status_code == 409


def test_delayed_thread_race(manager, monkeypatch, tmp_path):
    gate, release = Barrier(2), Event()
    jobs = []
    original = TrainingJob.run

    def delayed(job):
        jobs.append(job)
        assert release.wait(10)
        original(job)

    def compete(name):
        gate.wait(5)
        try:
            return start(name)
        except HTTPException as exc:
            return exc.status_code

    monkeypatch.setattr(TrainingJob, 'run', delayed)
    monkeypatch.setattr(train, 'load_tokenizer', lambda: (_ for _ in ()).throw(ValueError('fake preflight')))
    try:
        with ThreadPoolExecutor(2) as pool:
            results = list(pool.map(compete, ('A', 'B')))
        assert results.count({'status': 'started'}) == results.count(409) == 1
        owner = manager.job
        assert web.training_status()['state'] == 'queued'
        conflict(web.stop_training)
        conflict(start)
        assert manager.job is owner
        with monkeypatch.context() as mp:
            mp.setattr(web, 'training_manager', web.TrainingJobManager())
            conflict(start)
            conflict(web.stop_training)
        assert not list(tmp_path.iterdir())
    finally:
        release.set()
        for job in jobs:
            job.join(10)
    assert len(jobs) == 1 and not jobs[0].is_alive()
    assert manager.status()['state'] == 'failed' and 'fake preflight' in manager.status()['error']


@pytest.mark.parametrize('stage', ['construction', 'start'])
def test_launch_failure_retry(manager, monkeypatch, stage):
    def fail(*args, **kw):
        raise RuntimeError('injected launch failure')
    with monkeypatch.context() as mp:
        if stage == 'start':
            mp.setattr(TrainingJob, 'start', fail)
        else:
            mp.setattr(managers, 'TrainingJob', fail)
        with pytest.raises(HTTPException) as exc:
            start()
        assert exc.value.status_code == 500 and 'launch' in exc.value.detail.lower()
        assert manager.status()['state'] == 'failed' and manager.status()['error']
    monkeypatch.setattr(train, 'load_tokenizer', fail)
    assert start('retry') == {'status': 'started'}
    manager.job.join(10)
    assert manager.status()['completed'] and manager.status()['dataset'] == 'retry'


def test_validation_precedes_admission(manager):
    with pytest.raises(ValidationError):
        web.StartTrainingRequest(freeze_modules=None)
    with pytest.raises(HTTPException) as exc:
        web.start_training(web.StartTrainingRequest(module_config='invalid'))
    assert exc.value.status_code == 400 and manager.job is None
    conflict(web.stop_training)


@pytest.mark.parametrize('target,fail,expected', [(3, False, 'cancelled'), (1, False, 'completed'),
                                                  (3, True, 'failed')])
def test_stop_during_update_and_finalization(tiny, manager, monkeypatch, target, fail, expected):
    monkeypatch.setitem(web._MODEL_CONFIGS, 'tinystories', config.MODEL_TINYSTORIES)
    entered, proceed, publishing, finish = Event(), Event(), Event(), Event()
    adam, save = train.AdamW.step, train.save_checkpoint

    def update(opt, *args, **kw):
        entered.set()
        assert proceed.wait(20)
        return adam(opt, *args, **kw)

    def publish(*args, **kw):
        publishing.set()
        assert finish.wait(20)
        if fail:
            raise OSError('injected publication failure')
        save(*args, **kw)

    monkeypatch.setattr(train.AdamW, 'step', update)
    monkeypatch.setattr(train, 'save_checkpoint', publish)
    start(steps=target)
    owner = manager.job
    try:
        assert entered.wait(20), manager.status()
        assert manager.status()['state'] == 'running'
        conflict(start)
        assert web.stop_training() == web.stop_training() == {'status': 'stopping'}
        proceed.set()
        assert publishing.wait(20)
        assert manager.status()['state'] == 'stopping' and manager.status()['running']
        conflict(start)
        assert manager.job is owner
        with monkeypatch.context() as mp:
            mp.setattr(web, 'training_manager', web.TrainingJobManager())
            conflict(start)
    finally:
        proceed.set()
        finish.set()
        owner.join(20)
    result = manager.status()
    assert result['state'] == expected and result['completed'] and not result['running']
    assert bool(result['error']) == fail
    conflict(web.stop_training)


@pytest.mark.parametrize('failure', [None, 'preflight', 'iteration', 'publication'])
def test_typer_exit(monkeypatch, caplog, failure):
    closed = []
    def fake(**kwargs):
        try:
            if failure == 'preflight':
                raise ValueError('preflight rejected')
            yield {'step': 1}
            if failure:
                raise RuntimeError(failure + ' failed')
        finally:
            closed.append(True)
    monkeypatch.setattr(cli, 'run_training', fake)
    with caplog.at_level(logging.ERROR):
        result = CliRunner().invoke(cli.app, ['train', '--dataset', 'fixture'])
    assert closed == [True]
    if failure:
        assert result.exit_code != 0 and failure in result.output and 'Training job failed' in caplog.text
    else:
        assert result.exit_code == 0


def test_cli_closes_on_interrupt(monkeypatch):
    class Interrupted:
        closed = False

        def __iter__(self):
            yield {'step': 1}
            raise KeyboardInterrupt

        def close(self):
            self.closed = True

    stream = Interrupted()
    monkeypatch.setattr(cli, 'run_training', lambda **kw: stream)
    result = CliRunner().invoke(cli.app, ['train'])
    assert result.exit_code != 0 and stream.closed


def test_cleanup_failure_overrides_cancellation(manager, monkeypatch, tmp_path):
    from train import training_job
    from train.ownership import Writer

    def cancelled(**options):
        yield {'step': 1}
        return True

    close = Writer.close

    def cleanup(owner):
        close(owner)
        raise OSError('injected close failure')

    monkeypatch.setattr(training_job, 'run_training', cancelled)
    with monkeypatch.context() as mp:
        mp.setattr(Writer, 'close', cleanup)
        start()
        manager.job.join(10)
        assert manager.status()['state'] == 'failed' and 'close failure' in manager.status()['error']
    with Writer(tmp_path):
        pass
