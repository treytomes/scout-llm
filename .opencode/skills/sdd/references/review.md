# Review and accept

Follow SDD.md §3 and §5. Run this checklist for every draft:

- Goal quotes the request; requirements answer it.
- Baseline measured; spikes recorded and fallbacks considered.
- Decisions explicit with proposed answers; no undecided implementer choices.
- ACs name headless checks or written manual procedures/checkers.
- Fields/options used, precedence and ordering clear.
- Consistent with code and other accepted specs; parent/request links present.
- Independently deliverable and sized for one decisions sitting/suite run.

Use a fresh-context reviewer for public interfaces, formats, schemas, security,
more than three owner decisions, or multiple components/repos. Otherwise checklist
only unless the owner requests deeper review. Give the issue and code, not your
conclusions. A failed/unavailable review is not a clean review; report and retry.

Findings get IDs, evidence (check, measurement, file/line), and verdicts: fix now,
plan → spec for work too large here, or keep with a reason. Fix one-sentence gaps
now. Post structured Markdown findings on the issue.

## Re-review

Any contract change (Requirements, Acceptance criteria, Decisions, Out of scope,
Risks, or sub-issue deliverables) needs fresh-context review before the next owner
decision. Amendments and substantial new scope get full review. Finding fixes get
scoped re-review even when adding a requirement: settle the findings, check changed
sentences for contradictions, and report unrelated observations as owner notes.
Delivery/correction records and meaning-preserving typos need none; say why.

## Acceptance

Resolve Decisions for the owner into Decisions (owner, date). The owner approves
the resulting contract revision. Record date, owner's words, approved contract
text or SHA-256 fingerprint and included/omitted sections in a comment, then apply
`sdd:accepted` at their request. A label alone proves no revision was approved.
Check approval came before behavior-changing edits; commit history is only supporting
evidence. Batch acceptance says what was weighed, not just "as proposed".
