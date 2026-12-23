#!/usr/bin/env python3
"""Read-only GitHub PR merge and required target-branch Actions verification.

Exit: 0 passed, 1 failed/canceled, 2 closed unmerged, 3 pending/timeout,
4 usage/unreadable, 5 missing/skipped/blocked evidence.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from check_issue_refs import references


class Unreadable(Exception):
    pass


def gh_json(*args: str):
    try:
        result = subprocess.run(
            ["gh", *args], check=True, capture_output=True, text=True,
            encoding="utf-8", timeout=30,
        )
        return json.loads(result.stdout)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise Unreadable("gh failed or returned invalid JSON") from exc


def repository() -> str:
    data = gh_json("repo", "view", "--json", "nameWithOwner")
    repo = data.get("nameWithOwner") if isinstance(data, dict) else None
    if not isinstance(repo, str) or not re.fullmatch(r"[\w.-]+/[\w.-]+", repo):
        raise Unreadable("could not identify the repository")
    return repo


def pr_data(pr: int, repo: str) -> dict:
    data = gh_json(
        "pr", "view", str(pr), "--repo", repo, "--json",
        "number,state,title,baseRefName,mergeCommit",
    )
    if not isinstance(data, dict) or data.get("number") != pr:
        raise Unreadable("invalid PR response")
    if data.get("state") not in {"OPEN", "CLOSED", "MERGED"}:
        raise Unreadable("unknown PR state")
    if not isinstance(data.get("title"), str) or not isinstance(data.get("baseRefName"), str):
        raise Unreadable("missing PR title or target branch")
    return data


def merge_sha(data: dict) -> str | None:
    commit = data.get("mergeCommit")
    sha = commit.get("oid") if isinstance(commit, dict) else None
    return sha if isinstance(sha, str) and re.fullmatch(r"[0-9a-fA-F]{40,64}", sha) else None


def workflow_result(runs, required: list[str], sha: str, target: str) -> tuple[int, str]:
    if not isinstance(runs, list):
        raise Unreadable("invalid Actions run list")
    latest: dict[str, dict] = {}
    for run in runs:
        if not isinstance(run, dict):
            raise Unreadable("invalid Actions run")
        name = run.get("workflowName")
        if name not in required:
            continue
        if (run.get("headSha") != sha or run.get("headBranch") != target
                or run.get("event") != "push"):
            raise Unreadable("Actions response does not match the merge commit/branch/event")
        if not isinstance(run.get("databaseId"), int) or run["databaseId"] <= 0:
            raise Unreadable("missing Actions run ID")
        if name not in latest or run["databaseId"] > latest[name]["databaseId"]:
            latest[name] = run

    missing = [name for name in required if name not in latest]
    failures, blocked, pending = [], [], []
    for name, run in latest.items():
        status, conclusion = run.get("status"), run.get("conclusion")
        if status == "completed":
            if conclusion in {"failure", "cancelled", "timed_out", "startup_failure"}:
                failures.append(name)
            elif conclusion != "success":
                blocked.append(f"{name} ({conclusion or 'no conclusion'})")
        elif status in {"queued", "in_progress", "waiting", "pending", "requested"}:
            pending.append(name)
        else:
            raise Unreadable(f"unknown Actions status for {name}")
    if failures:
        return 1, "required workflows failed/canceled: " + ", ".join(failures)
    if blocked:
        return 5, "required workflows skipped/blocked: " + ", ".join(blocked)
    if missing:
        return 5, "missing required workflows: " + ", ".join(missing)
    if pending:
        return 3, "waiting for required workflows: " + ", ".join(pending)
    return 0, "required push workflows passed: " + ", ".join(required)


def actions_result(repo: str, sha: str, target: str, required: list[str]) -> tuple[int, str]:
    runs = gh_json(
        "run", "list", "--repo", repo, "--commit", sha, "--branch", target,
        "--event", "push", "--limit", "100", "--json",
        "databaseId,status,conclusion,workflowName,headSha,headBranch,event",
    )
    return workflow_result(runs, required, sha, target)


def watch(pr: int, repo: str, required: list[str], interval: int, minutes: int) -> int:
    deadline = time.monotonic() + minutes * 60
    unread, missing = 0, 0
    while True:
        try:
            data = pr_data(pr, repo)
            state = data["state"]
            if state == "CLOSED":
                print(f"CLOSED: PR #{pr} without merging")
                return 2
            if state == "MERGED":
                sha, target = merge_sha(data), data["baseRefName"]
                if not sha or not target:
                    print(f"MERGED: PR #{pr}; no merge commit/target to verify")
                    return 5
                code, message = actions_result(repo, sha, target, required)
                label = f"MERGED: PR #{pr} into {target} as {sha[:8]}"
                if code in {0, 1} or (code == 5 and not message.startswith("missing")):
                    print(f"{label}; {message}")
                    return code
                if message.startswith("missing"):
                    missing += 1
                    if missing >= 10:
                        print(f"{label}; {message}")
                        return 5
                else:
                    missing = 0
            else:
                missing = 0
                label, message = f"PR #{pr} is open", "waiting for merge"
            unread = 0
        except Unreadable as exc:
            unread += 1
            label, message = f"PR #{pr}", str(exc)
            if unread >= 5:
                print(f"UNREADABLE: {label}; {message}")
                return 4
        if time.monotonic() >= deadline:
            print(f"TIMEOUT: {label}; {message}")
            return 3
        time.sleep(interval)


def git_ok(*args: str) -> bool:
    return subprocess.run(["git", *args], capture_output=True).returncode == 0


def handoff(issue: int, target: str, pr: int, repo: str, required: list[str]) -> int:
    data = pr_data(pr, repo)
    if data["state"] != "MERGED":
        print(f"FAIL  PR #{pr} is {data['state']}, not merged")
        return 2 if data["state"] == "CLOSED" else 3
    sha = merge_sha(data)
    if not sha:
        print("FAIL  no merge commit to verify")
        return 5
    if data["baseRefName"] != target or not references(data["title"], issue, repo):
        print("FAIL  PR title/target does not match this repository's issue and branch")
        return 1
    if target.startswith("-") or not git_ok("check-ref-format", "--branch", target):
        print("FAIL  invalid target branch")
        return 1
    ref = f"refs/remotes/origin/{target}"
    if not git_ok("fetch", "--quiet", "origin", f"+refs/heads/{target}:{ref}"):
        print("FAIL  could not fetch target branch")
        return 1
    if not git_ok("merge-base", "--is-ancestor", sha, ref):
        print("FAIL  PR merge commit is not on the fetched target branch")
        return 1
    hook = subprocess.run(["git", "config", "--get", "core.hooksPath"], capture_output=True, text=True)
    if hook.stdout.strip() != ".githooks" or not os.access(Path(".githooks/commit-msg"), os.X_OK):
        print("FAIL  commit-msg hook is not active/executable")
        return 1
    print(f"PASS  PR #{pr} references #{issue}; merge commit is on origin/{target}; hook active")
    code, message = actions_result(repo, sha, target, required)
    print(f"{'PASS' if code == 0 else 'FAIL'}  {message}")
    if code == 0:
        print("Ready for delivery record and owner approval; this check never closes an issue.")
    return code


def positive(value: str) -> int:
    if not re.fullmatch(r"[1-9][0-9]*", value):
        raise argparse.ArgumentTypeError("must be a positive issue/PR number (without #)")
    return int(value)


def nonnegative(value: str) -> int:
    if not re.fullmatch(r"[0-9]+", value):
        raise argparse.ArgumentTypeError("must be a nonnegative integer")
    return int(value)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    watcher = sub.add_parser("watch")
    watcher.add_argument("pr", type=positive)
    watcher.add_argument("interval", nargs="?", type=nonnegative, default=60)
    watcher.add_argument("timeout", nargs="?", type=nonnegative, default=1440)
    check = sub.add_parser("handoff")
    check.add_argument("issue", type=positive)
    check.add_argument("target")
    check.add_argument("pr", type=positive)
    try:
        args = parser.parse_args()
    except SystemExit as exc:
        return 0 if exc.code == 0 else 4
    required = [name.strip() for name in os.environ.get("SDD_REQUIRED_WORKFLOWS", "ci").split(",")]
    if not all(required) or len(required) != len(set(required)):
        print("UNREADABLE: required workflow names must be nonempty and unique", file=sys.stderr)
        return 4
    try:
        repo = repository()
        if args.mode == "watch":
            return watch(args.pr, repo, required, args.interval, args.timeout)
        return handoff(args.issue, args.target, args.pr, repo, required)
    except (Unreadable, OSError, subprocess.SubprocessError) as exc:
        print(f"UNREADABLE: {exc}", file=sys.stderr)
        return 4


if __name__ == "__main__":
    sys.exit(main())
