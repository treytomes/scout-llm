#!/bin/sh
# All Python suites, one coverage run; nonzero for failure, empty suites, or skips.
set -eu
cd "$(dirname "$0")/.."
py=${PYTHON:-python3}
mkdir -p .test-results
export PYTHONPATH="$PWD/src/server:$PWD/src/cdk${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=""
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
"$py" -m coverage erase
rc=0
"$py" -m coverage run -m pytest . --ignore=.opencode --ignore=.venv --ignore=electron/node_modules --continue-on-collection-errors --junitxml=.test-results/junit.xml "$@" || rc=$?
"$py" -m coverage report || rc=1
"$py" -m coverage json -o .test-results/coverage.json || rc=1
"$py" -m coverage xml -o .test-results/coverage.xml || rc=1
"$py" - <<'CHECK' || rc=1
import xml.etree.ElementTree as ET
root = ET.parse('.test-results/junit.xml').getroot()
suites = list(root.iter('testsuite'))
count = sum(int(s.get('tests', 0)) for s in suites)
skips = sum(int(s.get('skipped', 0)) for s in suites)
print(f'Test report: {count} cases; {skips} skips (allowlist: none).')
if not count or skips:
    raise SystemExit(1)
CHECK
exit "$rc"
