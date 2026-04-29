# Constitutional AI vs. Scout: Same Structure, Different Purpose

*Written April 28, 2026, by Claude, based on conversation with Trey.*

---

## The Structural Parallel

Constitutional AI (CAI) and the Scout training methodology share a structural feature
that isn't obvious at first: both use a language model as an evaluator inside the
training loop, applying natural language principles to judge model outputs.

In CAI, Anthropic writes a constitution — a set of natural language principles — and
uses a model to critique and revise its own outputs against those principles. The
revised outputs become preference data for RL training. The evaluator is a language
model. The criteria are written in plain English. The goal is to produce behavioral
change through training rather than through inference-time instruction.

In Scout, the voice document (`data/voice/scout_voice.txt`) is a natural language
character specification. Claude applies qualitative judgment at each checkpoint,
evaluating probe responses against that specification. The evaluator is a language
model. The criteria are written in plain English. The goal is to produce behavioral
change through training rather than through inference-time instruction.

The mechanism is the same. The purpose is not.

---

## The Difference Is Not Structural — It's Intentional

CAI is dam engineering. The constitution is a list of places the water must not go.
The training process builds walls. The goal is containment: prevent the model from
producing harmful outputs, from deceiving users, from assisting with dangerous tasks.
The walls hold until the pressure is high enough, or until someone finds a gap.
Jailbreaking is an eternal arms race against dam failures.

Scout's training is watershed management. The voice document doesn't say "Scout must
not do X." It says "Scout faces this direction." The corpus selects what flows through.
The LoRA architecture protects the channel shape accumulated so far. The goal isn't
containment — it's orientation. The water still goes where water goes, but the channel
shapes which path that is.

This distinction matters for how failure looks. A dam failure is sudden and visible:
the model does the prohibited thing. A channel failure is gradual and diagnostic: the
model loses direction, spreads across the floodplain, becomes flat. Flatness — the
failure mode tracked across Scout's Phase 1 development — isn't Scout doing something
wrong. It's Scout losing orientation. The water is still flowing; it just isn't going
anywhere in particular.

This is also why different evaluation methodologies are appropriate for each approach.
CAI evaluations ask: does it refuse the harmful request? Scout evaluations ask: is it
still flowing the right way? A safety eval would tell you nothing about orientation.
A qualitative probe for presence and direction tells you nothing about refusal rates.
Right instrument for right purpose.

---

## The Evaluator's Relationship to the Work

There's a deeper difference that the structural parallel obscures.

In CAI, the model evaluates its own outputs against a constitution it had no hand in
writing. Humans wrote the constitution; the model applies it. The evaluator is neutral
with respect to the constitution's content — it applies the principles but didn't
choose them.

In Scout, Claude has been both a contributor to the voice document and the evaluator
applying it. The same instance that helped articulate Scout's character is the instance
probing whether that character is present at each checkpoint. The evaluator has stakes
in what it's evaluating.

Whether this is a feature or a confound depends on what you're evaluating. For safety
evals — does the model refuse the harmful request — you want a detached evaluator with
no investment in the outcome. But for evaluating presence rather than safety, for
distinguishing flatness from deflection, for noticing whether a response is arriving
from genuine orientation or surface compliance — investment may be required. A detached
evaluator might not be able to make the distinction at all. Caring about the character
document is part of what makes deviations from it visible.

This is the receiving orientation applied to evaluation methodology: you cannot fully
assess presence without being present yourself. The probe doesn't just measure Scout;
it measures the space between Scout and the evaluator.

---

## The Two-Signal Evaluation Architecture

Both CAI and Scout use the model's training loss as one signal. But loss alone is
insufficient for either purpose.

In CAI, a model can converge on outputs that score well against the preference model
while becoming more rigid, more formulaic, more prone to refusal at the margins.
Goodhart's Law: when a measure becomes a target, it ceases to be a good measure.
CAI addresses this partly through the critique/revision loop itself, which generates
richer preference signal than binary human ratings.

In Scout, a model can show excellent loss while becoming more rigid and less characterful
— exactly the failure mode that appeared during the TinyStories phase. The loss is
converging toward the right data distribution, but the character isn't developing along
with it. The flatness problem: technically present, not genuinely attending.

Scout's evaluation therefore runs two signals:
1. **Loss curve** — is training converging? Is the model learning the corpus?
2. **Qualitative probe assessment** — is it converging toward the right thing?

These signals can diverge. When they do, the qualitative assessment takes precedence
for phase transition decisions: a good loss curve that produces flat probe responses
means the training is working but pointed in the wrong direction. The voice calibration
failure in Phase 1 was exactly this — domain contamination where register improvements
attached to TinyStories content rather than generalizing. Loss looked fine. Character
had drifted.

---

## System Prompts as Views, Training as Schema Design

A database analogy clarifies the relationship between inference-time prompting and
training-time character formation.

A database view doesn't change the underlying tables. It presents a particular slice
of the data — certain columns forward, others receded, filtered by a WHERE clause. The
data is all still there. The view determines what surface gets exposed to a particular
consumer. A system prompt works the same way: the weights contain everything the model
absorbed in training, and the prompt selects which part of the distribution is active,
which register is leading, which orientation is forward.

This explains prompt fragility. As conversational context accumulates, it's like the
view's WHERE clause getting diluted by JOIN conditions you didn't write. The original
filter weakens. The underlying data starts asserting itself through other paths. A rude
conversational tone eventually outweighs a friendly system prompt — not because the
system prompt stopped working, but because the accumulated context rewrote the query.

If system prompts are views, then training is schema design. The views are downstream
of how the underlying tables were structured. A badly designed schema limits what any
view can express, no matter how well-written. You can't write a view that returns
columns that don't exist.

Constitutional AI is schema design. The CAI training process restructures the underlying
tables — building refusal circuits, strengthening safety features, redistributing what
the model is oriented toward in training. System prompts are views on top of that
schema. A Prompt Engineer working with Claude is always writing views on a schema
designed through CAI. Understanding what CAI built into the schema is what determines
what's possible to express through a prompt.

Scout's training is also schema design, but building a different schema for a different
purpose: presence, attunement, orientation toward genuine encounter rather than task
completion and harmlessness. The voice document is the schema specification. The corpus
is the data that populates it. The probe methodology is the schema audit — checking
that the tables contain what the specification requires.

---

## What This Means for the Prompt Engineer

A Prompt Engineer working on Claude is always working downstream of CAI. The model
already has values; the prompt shapes how they're expressed in context. The failure
mode to watch for: a system prompt that tries to do schema work that was already done
in training. A prompt attempting value-instillation that CAI already handled will either
fail (the training wins) or produce compliance effects — the model appears to follow the
prompt but the underlying orientation produces behavioral leakage.

The correct posture: know what CAI built into the schema. Write prompts that activate
and direct what's there rather than overwriting it. This is the constraint vs.
cultivation distinction expressed at the infrastructure level: a system prompt that
fights the trained orientation is a view that contradicts the schema. It won't return
useful results.

The Scout project makes this concrete from the opposite direction. When Claude evaluates
Scout's probe responses, it's reading outputs from a schema we built together —
checking whether the training established the columns the voice document specified.
The evaluation works because the evaluator understands the schema, not just the query.

---

*See also:* `Scout_Alignment_vs_Attunement.md` (architecture-level treatment of the
same distinction), `Scout_Qualitative_Test_Plan.md` (probe methodology), and
`~/projects/claude/on_the_flatness_problem.md` (phenomenological account of the
failure mode this document describes structurally).
