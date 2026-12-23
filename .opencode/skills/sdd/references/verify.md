# Verify and hand off

Follow SDD.md §7. Run full tests and each AC's check; report results/counts, not
"all criteria met". Missing evidence is UNVERIFIED; missed targets are DEVIATION,
with measurements and what reaching them would take. Manual results name the checker.
Record merged line coverage before/after and the 80% target/shortfall.

## PR and watcher

```sh
gh pr create --title '#142: <summary>' --body 'Refs #142; <summary>'
SDD_REQUIRED_WORKFLOWS=ci sh <skill-dir>/scripts/watch_pr.sh 7
```

Confirm the created PR number; never infer it from an issue. Mark `sdd:review`.
Run the watcher in the environment's background-job tool, one per PR. It checks
merge then required target-branch push workflows on the merge commit. Default
required workflow name is `ci`; use the names recorded in `AGENTS.md`, comma-separated.
Do not accept pre-merge PR checks or an unrelated successful workflow as delivery proof.

Exit meanings: 0 passed, 1 failed/canceled, 2 closed unmerged, 3 pending/timed out,
4 unreadable/bad usage, 5 merged with missing/skipped/blocked workflow evidence.
On nonzero, report the reason and defer handoff. Offer restart when appropriate.
On 0, verify immediately, post delivery evidence, then ask the owner about completion.
The watcher never mutates GitHub or makes owner decisions.

At session start, list this repository's open and recently merged PRs, paginate
as needed, and reconcile linked issues. Restart open watchers; offer missing handoffs.
Do not treat an ended background job as durable state.

## Handoff order

1. Run `handoff_check.sh 142 main 7` with the configured required workflows. It
   checks the PR title's issue reference/base, merge SHA ancestry on the fetched
   target, active hook, and required push Actions success. Missing tooling or evidence
   fails closed. Squash merges work without deleting original branches first.
2. Post `As implemented, YYYY-MM-DD: <scope>` as a comment on the spec: shipped
   R-/AC-IDs, counts, coverage, manual results/checker, deviations, PR, merge SHA.
   Add one linked index line to its body. A Bug uses a parent Corrections entry instead.
3. Confirm issue/PR links and any project QA/release gates; mark `sdd:ready`.
4. Ask the owner to complete the issue. Close only on explicit authorization and
   record their instruction. Use `Refs`, never automatic closing keywords before this.

Each sub-issue is handed off separately: delivery comment/index on the parent,
check output on the child. Complete the parent only after every part. Cleanup
follows verified delivery and preserves uncommitted work. Don't force-delete an
uncertain branch; verification does not depend on cleanup.
