"""#26: real Linux directory locks on disposable directories only."""
import csv
import os
from pathlib import Path
import select
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import datasets
import pytest
from typer.testing import CliRunner

import cli
import config
from routes import training as web
from scripts import phase_transition, voice_calibration_train as calibration
from train import ownership, publication, train, training_job_manager as managers
from train.ownership import Writer, WriterBusy
from tests.test_phase_training import tiny, run
from tests.test_phase_admission import inventory, forbidden, stub_scoring
from tests.test_training_lifecycle import manager, start, conflict


@pytest.mark.parametrize('alias', [False, True])
def test_external_owner_excludes_all_participants(tmp_path, manager, monkeypatch, capsys, alias):
    root = tmp_path / 'root'
    root.mkdir()
    path = tmp_path / 'alias'
    path.symlink_to(root, target_is_directory=True)
    monkeypatch.setattr(config, 'CHECKPOINT_DIR', path if alias else root)
    monkeypatch.setattr(train, 'load_tokenizer', forbidden)
    monkeypatch.setattr(phase_transition, 'load_tokenizer', lambda: None)
    monkeypatch.setattr(datasets, 'load_from_disk', forbidden)
    monkeypatch.setattr(calibration, 'load_score_cache', forbidden)
    monkeypatch.setattr(calibration, 'prepare_dataset', forbidden)
    monkeypatch.setattr(train, 'build_log_path', forbidden)
    with Writer(root):
        conflict(start)
        assert manager.job is None
        conflict(web.stop_training)
        with pytest.raises(WriterBusy):
            run(1)
        with pytest.raises(WriterBusy):
            calibration.run_calibration_training('fake', 10, .001)
        monkeypatch.setattr(sys, 'argv', ['calibration', '--regex-only'])
        with pytest.raises(SystemExit) as exc:
            calibration.main()
        assert exc.value.code and 'Another writer' in capsys.readouterr().err
        for args in ([], ['--activate']):
            with pytest.raises(WriterBusy):
                phase_transition.main(args)
        result = CliRunner().invoke(cli.app, ['train'])
        assert result.exit_code != 0 and 'Another writer' in result.output
        assert not inventory(root) and not list(tmp_path.glob('*.csv'))


def test_dry_run_and_calibration_ownership(tiny, tmp_path, monkeypatch, capsys):
    stub_scoring(monkeypatch, tmp_path)
    monkeypatch.setattr(sys, 'argv', ['calibration', '--regex-only', '--dry-run'])
    with Writer(tmp_path):
        calibration.main()
    assert (tmp_path / 'scores.json').exists()
    checked = []

    def check(_):
        with pytest.raises(WriterBusy):
            Writer(tmp_path)
        checked.append(True)
        raise ValueError('injected refusal')

    monkeypatch.setattr(train, 'check_calibration_source', check)
    monkeypatch.setattr(sys, 'argv', ['calibration', '--regex-only'])
    with pytest.raises(SystemExit) as exc:
        calibration.main()
    assert exc.value.code and checked == [True] and 'injected refusal' in capsys.readouterr().err
    with Writer(tmp_path):
        pass


def test_lazy_generator_and_pin(tiny, tmp_path, monkeypatch):
    stream = train.run_training('fixture', config.MODEL_TINYSTORIES, 1, 3, warmup_steps=1)
    with Writer(tmp_path):
        pass
    assert next(stream)['step'] == 1
    with pytest.raises(WriterBusy):
        run(1)
    stream.close()
    assert not list(tmp_path.glob('*.pt'))
    stream = train.run_training('fixture', config.MODEL_TINYSTORIES, 1, 3, warmup_steps=1)
    next(stream)
    other = tmp_path / 'other'
    monkeypatch.setattr(config, 'CHECKPOINT_DIR', other)
    list(stream)
    assert (tmp_path / 'latest.pt').exists() and not other.exists()
    with Writer(tmp_path):
        pass


def test_orphan_marker_and_close_on_error(tiny, tmp_path):
    marker = tmp_path / publication.MARKER
    marker.write_bytes(b'preserve')
    with pytest.raises(RuntimeError, match='interrupted'):
        run(1)
    with Writer(tmp_path):
        assert marker.read_bytes() == b'preserve'


def test_actual_process_death_and_fork(tmp_path):
    # The child stays alive after the lock owner's abrupt exit. Its copy
    # must already be closed, and it must not have unlocked the parent.
    code = '''
from train.ownership import Writer
import os, sys, select
owner = Writer(sys.argv[1])
if os.fork() == 0:
    print('child', flush=True)
    select.select([sys.stdin], [], [], 15)
    os._exit(0)
select.select([sys.stdin], [], [], 15)
os._exit(0)
'''
    env = dict(os.environ, PYTHONPATH=str(Path(ownership.__file__).resolve().parents[1]))
    with subprocess.Popen([sys.executable, '-c', code, str(tmp_path)], env=env, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True) as process:
        try:
            assert select.select([process.stdout], [], [], 10)[0]
            assert process.stdout.readline().strip() == 'child'
            with pytest.raises(WriterBusy):
                Writer(tmp_path)
            alias = tmp_path.parent / (tmp_path.name + '-alias')
            alias.symlink_to(tmp_path, target_is_directory=True)
            try:
                with pytest.raises(WriterBusy):
                    Writer(alias)
            finally:
                alias.unlink()
            with Writer(tmp_path / 'other'):
                pass
            process.kill()
            process.wait(5)
            assert not select.select([process.stdout], [], [], 0)[0]
            with Writer(tmp_path):
                pass
        finally:
            process.stdin.close()
            if process.poll() is None:
                process.kill()
            assert select.select([process.stdout], [], [], 10)[0]


def test_child_exit_and_exec_do_not_unlock_parent(tmp_path):
    with Writer(tmp_path) as owner:
        assert not os.get_inheritable(owner._fd)
        pid = os.fork()
        if pid == 0:
            os._exit(int(owner._fd in ownership._descriptors))
        assert os.waitpid(pid, 0)[1] == 0
        with pytest.raises(WriterBusy):
            Writer(tmp_path)
        subprocess.run([sys.executable, '-c', '''import os,sys
assert not any(os.path.realpath('/proc/self/fd/'+fd)==sys.argv[1] for fd in os.listdir('/proc/self/fd'))
''', str(tmp_path)], close_fds=False, check=True, timeout=10)


def test_lock_infrastructure_failure(manager, monkeypatch, tmp_path):
    def unsupported(*args):
        raise OSError('locking unsupported')
    with monkeypatch.context() as mp:
        mp.setattr(ownership.fcntl, 'flock', unsupported)
        with pytest.raises(web.HTTPException) as exc:
            start()
        assert exc.value.status_code == 500 and 'unsupported' in exc.value.detail
    with Writer(tmp_path):
        assert not inventory(tmp_path)


def test_simultaneous_log_creation(tmp_path):
    existing = tmp_path / 'training_2026-12-24_1.csv'
    existing.write_text('prior')
    gate = Barrier(2)

    def allocate(index):
        with Writer(tmp_path / str(index)):
            gate.wait(5)
            with train.open_training_log(tmp_path, '2026-12-24') as stream:
                writer = csv.writer(stream)
                writer.writerow(['step', 'loss'])
                writer.writerow([index, index / 10])
                return Path(stream.name)

    with ThreadPoolExecutor(2) as pool:
        paths = list(pool.map(allocate, [2, 3]))
    assert len(set(paths)) == 2 and existing.read_text() == 'prior'
    for i, path in enumerate(paths, 2):
        with path.open() as data:
            assert list(csv.DictReader(data)) == [{'step': str(i), 'loss': str(i / 10)}]


def test_csv_failure_releases_for_retry(tiny, tmp_path, monkeypatch):
    occupied = tmp_path / 'file'
    occupied.touch()
    with monkeypatch.context() as mp:
        mp.setattr(config, 'TRAINING_LOG_DIR', occupied)
        with pytest.raises(NotADirectoryError):
            run(1, warmup_steps=1)
    assert run(1, warmup_steps=1)[0]['step'] == 1


def test_stale_finish_cannot_release_successor(manager, monkeypatch, tmp_path):
    def fail():
        raise RuntimeError('preflight error')
    monkeypatch.setattr(train, 'load_tokenizer', fail)
    start()
    old = manager.job
    old.join(10)
    assert old.completed
    monkeypatch.setattr(managers.TrainingJob, 'start', lambda self: None)
    start('successor')
    try:
        manager.finish(old, 'completed', None)
        assert manager.status()['dataset'] == 'successor' and manager.status()['state'] == 'queued'
        with pytest.raises(WriterBusy):
            Writer(tmp_path)
    finally:
        manager.finish(manager.job, 'failed', 'fixture teardown')


@pytest.mark.parametrize('activate', [True, False])
def test_transition_command_busy_exit(tmp_path, activate):
    code = '''
import sys, config, runpy
from pathlib import Path
from ai_clients import tokenizer
config.CHECKPOINT_DIR = Path(sys.argv.pop(1))
tokenizer.load_tokenizer = lambda: None
runpy.run_path(sys.argv[0], run_name='__main__')
'''
    # Supply the script as argv[1] to python -c and run it as a command.
    code = 'import sys; sys.argv.pop(0)\n' + code
    env = dict(os.environ, PYTHONPATH=str(Path(ownership.__file__).resolve().parents[1]),
               HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1')
    with Writer(tmp_path):
        result = subprocess.run([sys.executable, '-c', code, phase_transition.__file__, str(tmp_path)]
                                + (['--activate'] if activate else []), env=env, text=True,
                                capture_output=True, timeout=60)
        assert result.returncode != 0 and 'Another writer' in result.stderr, result.stderr
        assert not inventory(tmp_path)
