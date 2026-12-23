#!/usr/bin/env python3
"""Check GitHub issue-reference syntax in a PR title and authored commit subjects."""
from __future__ import annotations

import argparse
import re
import subprocess
import sys

ISSUE_REF = re.compile(
    r"(?<![\w/.-])(?:(?P<repo>[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+))?"
    r"#(?P<number>[1-9][0-9]*)(?!\w)"
)
GENERATED = re.compile(r'^(?:Merge (?:branch|pull request|remote-tracking branch)\b|Revert ")')


def references(text: str, number: int | None = None, repo: str | None = None) -> bool:
    for match in ISSUE_REF.finditer(text):
        if number is not None and int(match["number"]) != number:
            continue
        if repo is not None and match["repo"] and match["repo"].lower() != repo.lower():
            continue
        return True
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--title", required=True)
    parser.add_argument("--base", required=True, help="trusted base commit SHA")
    parser.add_argument("--head", required=True, help="PR head commit SHA")
    args = parser.parse_args()
    # Accept only SHAs, not arbitrary git revisions/options supplied by PR content.
    if not all(re.fullmatch(r"[a-fA-F0-9]{40,64}", sha) for sha in (args.base, args.head)):
        parser.error("base and head must be full commit SHAs")
    failed = not references(args.title)
    print(f"{'FAIL' if failed else 'PASS'}  PR title references an issue")
    try:
        subjects = subprocess.check_output(
            ["git", "log", "--no-merges", "--format=%s", f"{args.base}..{args.head}"],
            text=True, encoding="utf-8",
        ).splitlines()
    except subprocess.CalledProcessError:
        print("FAIL  could not read PR commits", file=sys.stderr)
        return 1
    for subject in subjects:
        ok = bool(GENERATED.match(subject)) or references(subject)
        print(f"{'PASS' if ok else 'FAIL'}  {subject}")
        failed |= not ok
    print("References check syntax only; confirm issue existence and acceptance separately.")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
