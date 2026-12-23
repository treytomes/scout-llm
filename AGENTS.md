# Scout project guidance

## Spec-driven development
Follow https://github.com/treytomes/spec-driven-design/blob/6686cf9/SDD.md and use `.opencode/skills/sdd/` (also available through OpenClaw on rojo).
- No behavior change without an accepted spec issue, however small. Name the issue and compare its current contract with the approved revision before editing. If no accepted spec covers it, stop and offer to draft one.
- Documentation, tooling, CI, dependencies, and behavior-preserving refactors need only a lightweight issue with goal, scope, and verification.
- Repository: treytomes/scout-llm; default branch: main; owner: Trey (`treytomes`); no active Epic or GitHub Project selected.
- Issue kinds: epic, spec, bug, maintenance. Lifecycle: sdd:draft, sdd:accepted, sdd:building, sdd:review, sdd:ready, sdd:blocked, sdd:deferred. Use one lifecycle label at a time. Acceptance is a dated comment approving a contract revision, not a label alone.
- Owner alone decides acceptance, amendments, completion, cancellation, and deferral. Act only on explicit authorization; quote the owner's words in a dated issue comment. Shared writes, commits, pushes, merges, tags, releases, and settings need authorization.
- Tests: `sh scripts/test-all.sh`. Activate a Python 3.12 environment with `requirements-test.txt` installed (CPU PyTorch is sufficient). Discover Python tests throughout the repository; no allowed skips. No lint gate selected. No local services, AWS deployment, model downloads, or training are required by the existing unit tests. Existing failures must be reported, not excluded.
- Coverage: merged Python line coverage over `src/server` and `src/cdk`, target 80%, reporting rather than an enforced gate initially. Shell/C#/frontend coverage is not measured. TorchSharp checkpoint comparison is separate/manual and remains unverified.
- Required post-merge target-branch push workflow names: ci. Set `SDD_REQUIRED_WORKFLOWS=ci` for watch_pr.sh and handoff_check.sh. Workflow YAML alone does not enforce branch rules; main is currently unprotected.
- Commits and PR titles cite a real issue, e.g. `#1: adopt SDD workflow`. Confirm it is an issue in this repository, not a PR. The automated checker checks syntax only; verify existence/approval separately. Use `Refs #1`, never automatic Closes/Fixes/Resolves while owner completion is pending.
- Branches: feature/1_short_description. Hook: core.hooksPath=.githooks; each clone runs `sh .opencode/skills/sdd/scripts/install_hook.sh` once.
- Completion requires merged code, required target-branch Actions success for the merge SHA, delivery comment/index, any agreed QA gates, then explicit owner approval. Reconcile prior PRs when resuming. Do not close issues automatically.

## Development target
Project edits, builds, tests, and training target rojo `/home/trey/projects/scout-llm`, not the gateway kaboodle. Preserve Bionic and existing model hosting; serialize model requests. Do not start training or deploy AWS resources during workflow checks.

## Existing project context
See README.md for runtime instructions and TORCHSHARP.md for the C# port. CLAUDE.md contains historical architecture notes that may be stale; verify against code. System Python 3.10 cannot import typing.Self used in the normalizers; use Python 3.11+ (CI uses 3.12).
