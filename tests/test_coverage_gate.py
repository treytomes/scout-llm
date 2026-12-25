"""Exercise the real shared runner in disposable projects, never the parent reports."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


def run(tmp_path, covered=100, total=100, test='assert True', replacement=None):
    scripts = tmp_path / 'scripts'
    scripts.mkdir()
    for name in ('test-all.sh', 'check_coverage.py'):
        if (ROOT / 'scripts' / name).exists():
            shutil.copy(ROOT / 'scripts' / name, scripts)
    shutil.copy(ROOT / '.coveragerc', tmp_path)
    source = tmp_path / 'src/server'
    source.mkdir(parents=True)
    (source / 'used.py').write_text('x = 1\n' * covered)
    (source / 'unused.py').write_text('x = 2\n' * (total - covered))
    (tmp_path / 'test_example.py').write_text(
        'import used, pytest\n' + (f'def test_case():\n    {test}\n' if test else ''))
    env = dict(os.environ, PYTHON=sys.executable, PYTEST_DISABLE_PLUGIN_AUTOLOAD='1')
    for key in ('COVERAGE_FILE', 'COVERAGE_PROCESS_START', 'COVERAGE_RCFILE', 'PYTEST_ADDOPTS'):
        env.pop(key, None)
    reports = tmp_path / '.test-results'
    reports.mkdir()
    if replacement is not None:
        # Simulate a successful reporter emitting damaged data or nothing at all.
        (reports / 'coverage.json').write_text(json.dumps({'totals': {'covered_lines': 1, 'num_statements': 1}}))
        shim = tmp_path / 'python-shim'
        shim.write_text('''#!/bin/sh
if [ "$1 $2 $3" = "-m coverage json" ]; then
    if [ "$REPLACEMENT" != stale ]; then printf '%s' "$REPLACEMENT" > "$5"; fi
    exit 0
fi
exec "$REAL_PYTHON" "$@"
''')
        shim.chmod(0o700)
        env.update(PYTHON=str(shim), REAL_PYTHON=sys.executable, REPLACEMENT=replacement)
    result = subprocess.run(['sh', 'scripts/test-all.sh'], cwd=tmp_path, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60)
    assert (reports / 'coverage.xml').stat().st_size and (reports / 'junit.xml').stat().st_size, result.stdout
    if replacement is None:
        counts = json.loads((reports / 'coverage.json').read_text())['totals']
        assert (counts['covered_lines'], counts['num_statements']) == (covered, total), result.stdout
    return result


@pytest.mark.parametrize('covered,total,passes', [(7999, 10000, False), (80, 100, True), (81, 100, True)])
def test_exact_gate(tmp_path, covered, total, passes):
    result = run(tmp_path, covered, total)
    assert '1 passed' in result.stdout
    assert (result.returncode == 0) == passes, result.stdout


@pytest.mark.parametrize('replacement', ['stale', '', '{', '{}', '{"totals":null}',
    *[json.dumps({'totals': {'covered_lines': c, 'num_statements': n}})
      for c, n in [(0, 0), (1, 0), (2, 1), (-1, -2), (True, 1), (1, True), (80.0, 100), ('81', 100)]]])
def test_unusable_report(tmp_path, replacement):
    result = run(tmp_path, replacement=replacement)
    assert '1 passed' in result.stdout
    assert result.returncode != 0, result.stdout
    if replacement == 'stale':
        assert not (tmp_path / '.test-results/coverage.json').exists()


@pytest.mark.parametrize('test,marker', [('assert False', '1 failed'), ('pytest.skip()', '1 skipped'),
                                         ('', 'no tests ran'), ('pass\nraise RuntimeError()', '1 error')])
def test_coverage_cannot_mask_suite_failure(tmp_path, test, marker):
    result = run(tmp_path, test=test)
    assert marker in result.stdout and result.returncode != 0, result.stdout
