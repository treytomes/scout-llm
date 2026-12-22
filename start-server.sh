#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="$PROJECT_ROOT/.venv/bin/python"

if [[ ! -x "$PYTHON" ]]; then
    echo "Project Python environment not found. Run ./bootstrap.sh first." >&2
    exit 1
fi

cd "$PROJECT_ROOT"
exec "$PYTHON" -m uvicorn app:app \
    --app-dir "$PROJECT_ROOT/src/server" \
    --host 127.0.0.1 \
    --port 8000 \
    "$@"
