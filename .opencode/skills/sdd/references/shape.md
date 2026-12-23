# Shape a spec

Follow SDD.md §4. Ask questions before a design: who wants what, who uses it, how
changes reach them. Quote the request and source/date. Don't change implementation
code while shaping; authorized issue/draft writes are allowed.

Measure the baseline. Probe platform behavior; uncertain approaches get a spike
with questions, experiment, fallback and result before settling the design.

Use `assets/story-template.md`. Create an ordinary issue labeled `spec,sdd:draft`
only with authorization; link an optional parent Epic. Fill R-/AC-IDs, examples,
out of scope, risks, and Decisions for the owner with proposed answers.
Each AC names a headless check or a manual procedure/checker. No unexplained TBD,
optional behavior, hidden precedence, or unused fields. Avoid snapshot test counts.

With no requesting issue, cite the conversation/TODO directly. Do not create a
duplicate request issue. Update an existing source with the spec link. Create the
spec before citing its number; GitHub issues and PRs share a sequence.

Size for one sitting of decisions and one suite run (one sprint if used). Split
larger behavior work into independently accepted specs. Don't split merely to
carry delivery logs: use comments and index links.

Run `references/review.md`'s checklist, post results, and present the draft. Keep
it open/draft until the owner approves the contract revision.
