#!/bin/sh
# watch_pr.sh PR_ID [INTERVAL_SECONDS] [TIMEOUT_MINUTES]; read-only.
# SDD_REQUIRED_WORKFLOWS is a comma-separated list of workflow names (default ci).
set -u
dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
for py in "${PYTHON:-}" python3 python; do
  if [ -n "$py" ] && "$py" -c 'import sys; assert sys.version_info >= (3, 9)' >/dev/null 2>&1; then
    exec "$py" "$dir/github_check.py" watch "$@"
  fi
done
echo 'watch_pr: needs Python 3.9 or newer' >&2
exit 4
