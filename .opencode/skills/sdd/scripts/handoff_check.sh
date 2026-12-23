#!/bin/sh
# handoff_check.sh ISSUE_NUMBER TARGET_BRANCH PR_ID; run from the repo root.
# Checks the delivered merge SHA (including squash), not unrelated local refs.
set -u
dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
for py in "${PYTHON:-}" python3 python; do
  if [ -n "$py" ] && "$py" -c 'import sys; assert sys.version_info >= (3, 9)' >/dev/null 2>&1; then
    exec "$py" "$dir/github_check.py" handoff "$@"
  fi
done
echo 'handoff_check: needs Python 3.9 or newer and the GitHub CLI' >&2
exit 4
