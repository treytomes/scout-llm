#!/bin/sh
# install_hook.sh [--replace]; run inside a Git repo. Does not stage/commit files.
set -eu
replace=0
case "${1:-}" in
  '') [ "$#" -eq 0 ] || exit 2 ;;
  --replace) [ "$#" -eq 1 ] || exit 2; replace=1 ;;
  *) echo 'usage: install_hook.sh [--replace]' >&2; exit 2 ;;
esac
root=$(git rev-parse --show-toplevel) || exit 2
cd "$root"
previous=$(git config --get core.hooksPath || true)
if [ -n "$previous" ] && [ "$previous" != .githooks ]; then
  echo "install_hook: core.hooksPath='$previous'; integrate existing hooks manually." >&2
  exit 2
fi
mkdir -p .githooks
tmp=$(mktemp .githooks/commit-msg.XXXXXX)
trap 'rm -f "$tmp"' EXIT HUP INT TERM
cat > "$tmp" <<'HOOK'
#!/bin/sh
# Every authored commit subject references a GitHub issue, e.g. #142 R-2: ...
subject=$(head -n 1 "$1")
case "$subject" in
  'Merge branch '*|'Merge pull request '*|'Merge remote-tracking branch '*|'Revert "'*) exit 0 ;;
esac
if ! printf '%s\n' "$subject" | grep -qE '(^|[^[:alnum:]_/.-])([[:alnum:]_.-]+/[[:alnum:]_.-]+)?#[1-9][0-9]*([^[:alnum:]_]|$)'; then
  echo "commit-msg: subject must reference a GitHub issue (e.g. #142): $subject" >&2
  exit 1
fi
HOOK
if [ -e .githooks/commit-msg ] && ! cmp -s "$tmp" .githooks/commit-msg; then
  if [ "$replace" -ne 1 ]; then
    echo 'install_hook: existing hook differs; integrate manually or explicitly use --replace.' >&2
    exit 2
  fi
  if [ -e .githooks/commit-msg.bak ]; then
    echo 'install_hook: backup already exists; preserve it before replacing again.' >&2
    exit 2
  fi
  cp .githooks/commit-msg .githooks/commit-msg.bak
fi
mv "$tmp" .githooks/commit-msg
chmod +x .githooks/commit-msg
git config core.hooksPath .githooks
if ! grep -qxF '.githooks/* text eol=lf' .gitattributes 2>/dev/null; then
  # A leading newline avoids concatenating with an existing unterminated last line.
  printf '\n%s\n' '.githooks/* text eol=lf' >> .gitattributes
fi
echo 'install_hook: installed; core.hooksPath=.githooks. Review and stage changes yourself.'
