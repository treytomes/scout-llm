"""Offline contract checks for the standalone training monitor (#37)."""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import Mock

import pytest
import torch

SCRIPT = Path(__file__).resolve().parents[1] / 'src/monitoring/monitor_training.py'


@pytest.mark.parametrize('args', [['--help'], ['import']])
def test_clean_startup(tmp_path, args):
    env = dict(os.environ, HF_HUB_OFFLINE='1', CUDA_VISIBLE_DEVICES='')
    env.pop('PYTHONPATH', None)
    command = (['-c', 'import runpy,sys; runpy.run_path(sys.argv[1])', str(SCRIPT)]
               if args == ['import'] else [str(SCRIPT), *args])
    result = subprocess.run([sys.executable, *command], cwd=tmp_path, env=env,
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    if args == ['--help']:
        assert '--checkpoint' in result.stdout
    assert not (tmp_path / 'data').exists()


@pytest.fixture
def monitor(tmp_path, monkeypatch):
    # Give the real script disposable project data, never the operator's files.
    script = tmp_path / 'project/src/monitoring' / SCRIPT.name
    script.parent.mkdir(parents=True)
    shutil.copyfile(SCRIPT, script)
    (script.parents[1] / 'server').symlink_to(SCRIPT.parents[1] / 'server')
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(SCRIPT.parents[1] / 'server'))
    spec = importlib.util.spec_from_file_location('offline_monitor', script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.probe_checkpoint = Mock(return_value='I wonder how it ends.')
    return mod


@pytest.mark.parametrize('name,step', [('model_12500.pt', 12500), ('model_p1_100.pt', 100),
                                       ('model_p02_000.pt', 0), ('model_0.pt', 0)])
def test_numbered(monitor, name, step, monkeypatch):
    monkeypatch.setattr(torch, 'load', lambda *a, **kw: pytest.fail('loaded weights'))
    assert monitor.get_checkpoint_step(Path(name)) == step


@pytest.mark.parametrize('name', ['model_p_1.pt', 'model_+3.pt', 'model_-1.pt', 'model_４.pt',
                                  'model_3.pt.bak', 'model_123_extra.pt', 'other.pt',
                                  'model_2.pt\n', 'model_p٣_2.pt', 'model_4.PT', 'latest.bin'])
def test_invalid_name(monitor, name):
    with pytest.raises(ValueError):
        monitor.get_checkpoint_step(Path(name))


@pytest.mark.parametrize('step', [0, 42])
def test_latest(monitor, step):
    torch.save({'step': step}, 'latest.pt')
    assert monitor.get_checkpoint_step(Path('latest.pt')) == step


@pytest.mark.parametrize('payload', [{}, [], {'step': -1}, {'step': True}, {'step': '2'},
                                     {'step': 1.5}, None])
def test_bad_latest(monitor, payload):
    torch.save(payload, 'latest.pt')
    with pytest.raises(ValueError):
        monitor.get_checkpoint_step(Path('latest.pt'))


@pytest.fixture
def directory(tmp_path):
    folder = tmp_path / 'project/data/checkpoints'
    folder.mkdir(parents=True)
    decoy = tmp_path / 'data/checkpoints'
    decoy.mkdir(parents=True)
    (decoy / 'model_999.pt').touch()
    return folder


def stamp(path, ns):
    path.touch()
    os.utime(path, ns=(ns, ns))
    return path


def test_discovery(monitor, directory, capsys, monkeypatch):
    monkeypatch.setattr(torch, 'load', lambda *a, **kw: pytest.fail('loaded weights'))
    stamp(directory / 'model_9999.pt', 1000000000000000000)
    newest = stamp(directory / 'model_2.pt', 1000000000000000001)
    stamp(directory / 'model_1.pt', newest.stat().st_mtime_ns)
    stamp(directory / 'model_bad.pt', 2000000000000000000)
    (directory / 'model_3.pt').mkdir()
    (directory / 'model_4.pt').symlink_to(directory / 'missing')
    (directory / 'latest.pt').touch()
    assert monitor.get_latest_checkpoint() == newest
    errors = capsys.readouterr().err
    for name in ['model_bad.pt', 'model_3.pt', 'model_4.pt']:
        assert name in errors


@pytest.mark.parametrize('choice', ['auto', 'relative', 'absolute', 'latest'])
def test_report(monitor, directory, choice, tmp_path):
    logs = directory.parent / 'training_log'
    logs.mkdir()
    csv = 'step,loss,avg_loss,val_loss,lr\n'
    (logs / 'training_1.csv').write_text(csv + '9,1,2,3,0.1\n')
    decoy = tmp_path / 'data/training_log'
    decoy.mkdir()
    (decoy / 'training_2.csv').write_text(csv + '77,2,2,2,0.2\n')
    path = directory / 'model_p1_100.pt'
    path.touch()
    args = []
    if choice != 'auto':
        (directory / 'model_500.pt').touch()
        if choice == 'absolute':
            path = tmp_path / 'model_100.pt'
            path.touch()
        if choice == 'latest':
            path = directory / 'latest.pt'
            torch.save({'step': 100}, path)
        args = ['-c', str(path) if choice == 'absolute' else path.name]
    assert monitor.main(args) == 0
    reports = directory.parent / 'training_monitor'
    report, = reports.glob('eval_step_100_*.json')
    data = json.loads(report.read_text())
    assert data['step'] == 100 and Path(data['checkpoint']) == path
    assert data['loss_metrics']['step'] == 9
    assert len(data['probe_results']) == len(monitor.TEST_PROMPTS) == monitor.probe_checkpoint.call_count
    assert not (tmp_path / 'data/training_monitor').exists()
    monitor.save_report(data, 'custom')
    assert (tmp_path / 'custom' / report.name).exists() or list(Path('custom').glob('eval_step_100_*.json'))


@pytest.mark.parametrize('case', ['empty', 'missing', 'latest-only', 'scan', 'directory', 'stat',
                                  'bad', 'corrupt', 'metadata', 'absent', 'blank'])
def test_no_evaluation(monitor, directory, case, monkeypatch, capsys):
    args = []
    if case == 'missing':
        directory.rmdir()
    elif case == 'latest-only':
        torch.save({'step': 1}, directory / 'latest.pt')
    elif case == 'scan':
        monkeypatch.setattr(Path, 'iterdir', Mock(side_effect=PermissionError('denied')))
    elif case != 'empty':
        (directory / 'model_55.pt').touch()
        name = 'model_100.pt'
        if case == 'directory':
            (directory / name).mkdir()
        elif case == 'stat':
            (directory / name).symlink_to(directory / name)
        elif case == 'bad':
            name = 'model_100_extra.pt'
            (directory / name).touch()
        elif case in ('metadata', 'corrupt'):
            name = 'latest.pt'
            if case == 'metadata':
                torch.save({}, directory / name)
            else:
                (directory / name).write_bytes(b'broken')
        elif case == 'blank':
            name = ''
        args = ['--checkpoint', name]
    assert monitor.main(args) == 1
    err = capsys.readouterr().err
    assert err and 'Traceback' not in err
    if args and args[1]:
        assert args[1] in err
    monitor.probe_checkpoint.assert_not_called()
    assert not (directory.parent / 'training_monitor').exists()


def test_watch(monitor, directory, monkeypatch, capsys):
    scan = Path.iterdir
    steps = iter([10, 10, 3, 12])
    first = True

    def entries(folder):
        nonlocal first
        if folder == directory and first:
            first = False
            raise PermissionError('denied')
        return scan(folder)

    def tick(interval):
        assert interval == 7
        step = next(steps, None)
        if step is None:
            raise KeyboardInterrupt
        for path in directory.glob('model_*.pt'):
            path.unlink()
        (directory / f'model_p1_{step}.pt').touch()

    monkeypatch.setattr(Path, 'iterdir', entries)
    monkeypatch.setattr(monitor.time, 'sleep', tick)
    monitor.save_report = Mock()
    assert monitor.main(['--watch', '-c', 'missing.pt', '--interval', '7']) == 0
    assert 'denied' in capsys.readouterr().err
    assert [c.args[0]['step'] for c in monitor.save_report.call_args_list] == [10, 12]


def test_isolated_project_discovery(tmp_path, directory):
    script = tmp_path / 'project/src/monitoring' / SCRIPT.name
    script.parent.mkdir(parents=True)
    shutil.copyfile(SCRIPT, script)
    model = script.parents[1] / 'server/model'
    model.mkdir(parents=True)
    (model / '__init__.py').touch()
    (model / 'loader.py').write_text(
        'def load_model(path, device):\n    raise RuntimeError("fixture loader")\n')
    (directory / 'model_p1_103.pt').touch()
    env = dict(os.environ, HF_HUB_OFFLINE='1', CUDA_VISIBLE_DEVICES='')
    env.pop('PYTHONPATH', None)
    code = '''
import runpy, sys, types
sys.modules['transformers'] = types.SimpleNamespace(AutoTokenizer=None)
m = runpy.run_path(sys.argv[1])
path = m['get_latest_checkpoint']()
assert path.name == 'model_p1_103.pt'
assert m['get_checkpoint_step'](path) == 103
try:
    m['probe_checkpoint'](path, 'fixture')
except RuntimeError as e:
    assert str(e) == 'fixture loader'
else:
    raise AssertionError('did not use project loader')
'''
    result = subprocess.run([sys.executable, '-c', code, str(script)], cwd=tmp_path,
                            env=env, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr


def test_scan_error_identifies_directory(monitor, directory, monkeypatch, capsys):
    monkeypatch.setattr(Path, 'iterdir', Mock(side_effect=PermissionError('denied')))
    assert monitor.main([]) == 1
    assert str(directory) in capsys.readouterr().err
