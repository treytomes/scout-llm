# Build

Follow SDD.md §6 and §9. Read the issue. For behavior changes, compare the current
contract with its accepted revision before editing; missing/stale approval means
stop and return to shaping/review. Name the covering issue, mark `sdd:building`,
and use `feature/142_short_description`. Check the hook is active.

Documentation, tooling, CI, dependencies, and behavior-preserving refactoring need
only a lightweight issue: goal, scope, verification. No full spec, Epic, acceptance
cycle or independent spec review is required. An open issue can cover related
follow-ups; after it closes or scope changes, create a new issue with authorization.

Write checks before code. Observe failure on the intended behavior/defect, not a
missing helper/import/fixture. Make existing defect logic reachable unchanged first
if necessary. One command runs all suites and discovers new checks. Lint gates fail
on warnings; CI skips are allowlisted. Empty external-query checks need positive controls.

Aim for 80% line coverage, reported not gated unless agreed. Merge overlapping suite
data so a line counts once; weight disjoint source sets by covered/total lines.
Measure before/after, include untested source, report drops/shortfalls. Don't add
tests that assert nothing simply to raise coverage.

Commit subjects and PR titles cite the issue, e.g. `#142 R-2: resolve config paths`.
Cross-repo references use `owner/repo#142`. Confirm issue existence, not just syntax.
Never bypass the hook or use closing keywords on an owner-controlled issue.

Sub-issues use their own number/branch/PR, point to parent requirements and criteria,
and do not restate the spec. Mark the parent building with the first part.

When reality disagrees: stop, show evidence, ask. Amend contract before implementation,
record old text/reason/owner instruction, get full review, then approval of the new
revision. Re-measure stale baseline facts. Small local choices that change no contract
section belong in the delivery comment. Keep measuring during implementation.

Put short verified, dated platform gotchas in `AGENTS.md`; prune old ones and read
back escaped paths/text. Don't hide unrequested scope in a spec implementation.
