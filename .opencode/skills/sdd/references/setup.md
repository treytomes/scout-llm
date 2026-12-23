# Set up a project

Follow `SETUP.md` in the spec-driven-design repository. Read `AGENTS.md`, repository
identity/default branch, labels, Actions workflows, branch rules and merge settings.
Confirm owner and QA gates. Native sub-issues/Projects are optional, never assumed.

1. Draft a **lightweight setup issue** with goal, scope and verification. Create
   only with approval; capture its number before commits cite it. No full spec or
   mandatory Epic. With authorization, create the kind/lifecycle labels in SDD.md.
2. Agree one test command with suite discovery, nonzero failures, services/skip
   allowlist, lint policy, and merged line coverage against the reported 80% target.
3. Put project SDD settings near the top of `AGENTS.md`, using SETUP.md §3's template:
   hard behavior gate, lightweight exceptions, repository/branch, workflow names,
   revision-specific approval, owner decisions, checks, issue references, no auto-close.
4. Install the skill in `.opencode/skills/sdd/` and the hook with
   `sh <skill-dir>/scripts/install_hook.sh`. Preserve existing hooks/settings;
   review changes and stage manually. Record executable bits on Windows.
5. Add GitHub Actions PR/default-branch tests and issue-reference validation.
   Require their checks in branch rules with approval. Never run untrusted PR code
   using `pull_request_target`. Configure required target-branch push workflow names
   (`SDD_REQUIRED_WORKFLOWS`, default `ci`), not job names.
6. Merge OpenCode V2 permissions from SETUP.md §6 with existing config. Protect
   actual tool/write paths; prompts are not approval records. Do not save blanket
   approvals for owner-only writes. Use `/reload` if needed, not a restart.
7. Test hook, PR checks, watcher failure cases, issue formatting/concurrent edits,
   owner prompts, and no-auto-close behavior using authorized test issues/scratch repos.
8. Report what was tested and what is still unverified; complete the setup issue only
   after verification and owner authorization. Do not commit/push/merge without approval.
