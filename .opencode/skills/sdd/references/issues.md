# GitHub issue bodies and comments

GitHub bodies/comments are Markdown. No ADF converter or external issue tracker
is needed. Use `gh` or the connected GitHub tools, confirming actual tool capabilities.

```sh
gh issue view 142 --json number,title,body,state,labels,url
gh issue create --title '<summary>' --body-file draft.md --label spec --label sdd:draft
gh issue edit 142 --body-file draft.md
gh issue comment 142 --body-file results.md
```

All shared writes need authorization. Confirm repository identity first (`gh repo
view --json nameWithOwner`); use `--repo owner/repo` when necessary. Capture the
created issue's number/URL. Issues and PRs share numbering; do not guess references.
Cross-repo links use `owner/repo#142`. Quote references starting with `#` in the shell.

## Safe body updates

Keep the last-sent body as a temporary working copy, not a second status/spec source.
Before replacing a body, fetch the live body to a file and compare against the
last-sent version. If different, stop and reconcile the other edit. Edit only intended
sections; compare the diff before sending. Read back and compare after sending.
This catches many conflicts but is not an atomic lock against edits between read/write.
Do not claim conflict-proof updates. Preserve UTF-8 and use `--body-file`, not
interpolated shell strings containing arbitrary Markdown.

Keep delivery logs in comments and index them in the body. Move bulky background
records to comments before splitting a spec. Split only when the contract itself
is too large to review/deliver independently. Don't assume an unverified field limit.

## Approval and closure

Record approved contract text or SHA-256 fingerprint with included/omitted sections,
date and owner's words in an acceptance comment. Use a deterministic section order
and state the fingerprint method if used. Compare the same contract sections before
building; delivery comments/indexes are excluded. Labels summarize lifecycle, not approval.

Never use `Closes`, `Fixes`, or `Resolves` to bypass owner completion on PR merge.
Use `Refs #142`. Announce the issue/action/effect before owner-only writes and
record their authorization afterwards. GitHub shows the credential owner as author;
the comment records who made the decision.
