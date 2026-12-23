# Defects and keeping specs accurate

Follow SDD.md §8. Find the parent spec and whether the owner has completed it.
Canceled/superseded issues are not delivered specs.

## Before completion

Fix under the same issue/sub-issue. Mark building, write a regression check that
fails on the actual defect, then fix. If the contract is wrong, amend/review/approve
it before coding. Post a new dated delivery comment/index on the parent and repeat
verification/handoff. An incomplete child's defect does not need a duplicate Bug.

## After delivery

Create a Bug issue with authorization, label `bug`, link the parent spec and optional
Epic, name broken R-/AC-IDs and reproduction, and keep the delivered parent closed.
If the code is wrong and contract right, no amendment is needed. Otherwise amend
the parent's contract, fully review, and get approval of its new revision first.

Fix under the Bug's number/branch/PR, checks first. After merge and passing required
push workflows, add a dated Corrections entry to the parent: defect, fix, Bug issue,
affected R-/AC-IDs and PR. Do this before asking the owner to complete the Bug.
Read back links/edits; ordinary GitHub links replace special defect-link types.

New behavior is a new spec issue, not a defect or appended scope on a completed
spec. Delivery, Corrections and Amendments are dated records; never silently rewrite.
