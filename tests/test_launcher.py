"""Check the foreground launcher without a server, GUI or installed packages."""
import json
import os
from pathlib import Path
import select
import shutil
import signal
import subprocess
import sys

import pytest


@pytest.fixture
def launch(tmp_path):
    root = tmp_path / 'Scout project'
    root.mkdir()
    script = root / 'start.sh'
    shutil.copy2(Path(__file__).resolve().parents[1] / 'start.sh', script)
    tools = tmp_path / 'tools'
    tools.mkdir()
    for name in ('bash', 'dirname'):
        (tools / name).symlink_to(shutil.which(name))
    # No npm on PATH. Use a real executable as the venv stub, not a shell alias.
    python = root / '.venv/bin/python'
    python.parent.mkdir(parents=True)
    python.write_text(f'#!{sys.executable}\n' + '''
import json, os, signal, sys
print(json.dumps([os.getpid(), os.getcwd(), sys.argv[1:]]), flush=True)
if os.getenv('WAIT'):
    signal.pause()
sys.exit(37)
''')
    python.chmod(0o755)
    return root, script, python, dict(cwd=tmp_path, env={'PATH': str(tools)},
                                      stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


@pytest.mark.parametrize('args', [[], ['--reload', '--reload-dir', 'a directory', 'literal*', ''],
                                  ['--workers', '2', '--port', '8177']])
def test_launch_and_exit(launch, args):
    root, script, _, opts = launch
    with subprocess.Popen([script, *args], **opts) as proc:
        out, err = proc.communicate(timeout=10)
        assert proc.returncode == 37, err
        assert json.loads(out) == [proc.pid, str(root), [
            '-m', 'uvicorn', 'app:app', '--app-dir', str(root / 'src/server'),
            '--host', '127.0.0.1', '--port', '8000', *args]]


def test_no_environment(launch):
    _, script, python, opts = launch
    python.unlink()
    result = subprocess.run([script], timeout=10, **opts)
    assert result.returncode == 1
    assert './bootstrap.sh' in result.stderr


def test_signal_reaches_interpreter(launch):
    _, script, _, opts = launch
    opts['env']['WAIT'] = '1'
    with subprocess.Popen([script], **opts) as proc:
        try:
            assert select.select([proc.stdout], [], [], 10)[0]
            line = proc.stdout.readline()
            assert line.startswith('['), line
            assert json.loads(line)[0] == proc.pid
            proc.terminate()
            assert proc.wait(5) == -signal.SIGTERM
        finally:
            if proc.poll() is None:
                proc.kill()
