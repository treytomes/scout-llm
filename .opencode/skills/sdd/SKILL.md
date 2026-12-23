---
name: sdd
description: >-
  Spec-driven development with GitHub issues and pull requests. In a project using
  SDD, load BEFORE any behavior-changing edit, even a quick or one-line request
  with no ticket. Stop if no accepted spec covers it. Also use for shaping,
  reviewing, implementing an issue, opening a PR, verification, handoff, defects,
  and setup. Documentation and tooling need only a lightweight issue, not a full spec.
---

# Spec-driven development

`SDD.md` in the spec-driven-design repository defines the process and wins when
this skill disagrees. Report disagreements so the skill can be fixed. The process
is agent/model-neutral; OpenCode is the supported environment.

## Know the project

Read `AGENTS.md`: repository identity, default branch, labels, optional Epic,
owner-only decisions, required post-merge workflow names, and one test command.
If settings are incomplete, read `references/setup.md` and offer setup; don't guess.
Check `git config core.hooksPath` and the executable hook before committing.

Specs and work status live in GitHub issues. An Epic is an optional index; a
`spec` issue is a behavior contract; a `bug` issue is a delivered defect;
`maintenance` is lightweight work. PRs carry code, not a second spec/status copy.

## Read the matching stage

| Situation | Reference |
|---|---|
| New behavior request or draft | `references/shape.md` |
| Review or owner acceptance | `references/review.md` |
| Accepted behavior work or lightweight implementation | `references/build.md` |
| PR, checks, merge, completion | `references/verify.md` |
| QA failure or delivered defect | `references/defects.md` |
| Adoption / missing project settings | `references/setup.md` |
| Creating or editing issue bodies/comments | `references/issues.md` |

Read additional references as you reach their stages, not all at once.

## Rules at every stage

1. **No behavior change without an accepted spec.** Name its issue before editing
   and compare its contract with the approved revision. Size doesn't exempt work.
   If missing or uncertain, stop and offer to shape a spec. Documentation, tooling,
   CI, dependencies, and behavior-preserving refactors need only a lightweight
   issue (goal, scope, verification), without full spec acceptance or review.
2. **Owner-only decisions stay the owner's.** Acceptance, amendments, completion,
   cancellation, and deferral require explicit authorization. Say which issue,
   operation, and effect before writing. When acting for the owner, comment with
   date and their words. A label, merge, or permission prompt alone isn't approval.
3. **Acceptance binds to a contract revision.** Record approved text/fingerprint,
   owner and date. Contract sections are Requirements, Acceptance criteria,
   Decisions, Out of scope, and Risks. Review and approve amendments before coding.
4. **Every authored commit and PR title cites an issue** (`#142 R-2: ...`). Use
   `owner/repo#142` across repos; confirm it is an issue, not a PR. Never guess numbers.
   Generated merges/reverts are exempt but their PR/original commit must be traceable.
5. **No automatic issue completion.** Use `Refs #142`, not `Closes/Fixes/Resolves`.
   Watch PRs with `scripts/watch_pr.sh`, verify merge/checks, record delivery, then
   ask the owner to complete the issue. Reconcile prior PRs at session start.
6. **Evidence, not claims.** Run each AC's check, report counts, mark UNVERIFIED or
   DEVIATION. Manual checks have a written procedure and named checker. Aim for 80%
   line coverage; merge overlapping data and report before/after and shortfalls.
7. **No quiet divergence.** Stop on conflicts, show evidence, and ask. Don't add
   unrequested features or drop criteria. Amend/review/approve before implementation.
8. **Keep the spec accurate.** Delivery records are dated comments with body index
   links; Corrections and Amendments record later fixes/contract changes. Contract
   changes need fresh-context review: scoped for finding fixes, full for amendments.
9. **Shared writes need authorization.** Read-only inspection is fine. Do not create
   test issues, alter settings, commit, push, merge, tag, or release without approval.

If a step doesn't fit the repository or tools, explain the mismatch and propose
the smallest adaptation. Never silently weaken evidence or owner approval.
