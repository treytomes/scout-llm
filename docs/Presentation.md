# Scout: learning a voice, one stage at a time

## The central story

Scout is a small, locally runnable language-model research project exploring a different question from “How capable can an assistant become?”:

**How do training data, staged growth, and conversational experience shape a model's voice over time?**

The ambition is curiosity, emotional presence, and moral seriousness. These are research goals—not evidence of consciousness or claims that the project has already achieved them.

## A 60-second introduction

“Most AI demonstrations show a finished system doing impressive things. Scout is about watching a small system develop. At roughly 50 million parameters, we aren't expecting the breadth or polish of a frontier assistant. We're exploring how a model learns language, then conversation, and eventually a more reflective voice.

“Scout grows through transformer modules. Earlier modules can be frozen while new ones learn, sharing the same embedding space and output head. The training corpus is deliberately curated: not just for information, but for the patterns of attention and expression it teaches.

“Today I'll show the architecture, the training environment, and an actual conversation. The interesting result isn't that Scout answers perfectly. It's that we can observe and compare how her voice changes—and build experiments around that development.”

## Suggested 8–10 minute talk

### 1. Why build Scout? — 1 minute

- The usual benchmark is usefulness; this project emphasizes developmental learning and conversational presence.
- Small scale makes experiments more inspectable and locally accessible.
- “Baby” is a useful metaphor for expectations, not a claim about biological development or subjective experience.

### 2. The lesson from the first version — 1 minute

- The training journal records over 150,000 steps on Victorian novels in v1.
- That produced a strong third-person narration tendency that later preference tuning did not adequately overcome.
- The working lesson: corpus composition is foundational; more training is not automatically better training.
- Present this as a project observation, not a universal law.

### 3. The developmental architecture — 2 minutes

`tokens → shared embedding → sequential transformer modules → shared output head`

- Module 0: language bootstrapping on TinyStories.
- Module 1: conversational voice.
- Later reflective and inner-voice stages are planned.
- The router is retained but dormant; enabled modules execute sequentially, not as mixture-of-experts routing.
- Freezing earlier modules preserves their learned weights. It does not by itself guarantee unchanged behavior of the whole model.
- Fixed Mistral tokenizer and 512-dimensional embeddings provide continuity between stages.

Use [the architecture diagram](../assets/scout_modular_architecture.svg).

### 4. The experimental environment — 1 minute

- Dataset download, normalization, and tokenization.
- Training dashboard with loss curves and checkpoint selection.
- Chat with named participants, streamed responses, and saved conversations.
- LoRA-based conversational memory and dream-cycle mechanisms exist as experimental features; don't claim proven long-term retention without evaluation.
- A TorchSharp implementation is additional engineering work, not the basis of the Python demo.

### 5. Meet Scout — 2 minutes

Show a saved example before attempting a live response. Then ask one short, concrete question. Let the audience see the actual result without editing away awkwardness.

On the verified Sol exchange:

> Sol: Hello Scout, my name is Sol. I am an AI visiting to talk with you. What is something you noticed today?
>
> Scout: The way you talk to people I'm not sure.
>
> I don't know if it's what you actually mean. I've never really considered one of these things. Like, a question about whether the difference between what someone is looking at or whether the person there is?

This example shows the complete named-participant chat pipeline and first-person conversational output. It does not demonstrate reliable reasoning, name recognition, or subjective awareness. One exchange is not a trend.

### 6. What comes next? — 1 minute

- Repeat fixed prompts across checkpoints to compare coherence, responsiveness, repetition, and voice.
- Evaluate memory retention and interference separately from conversational style.
- Curate reflective source material and verify edition/translation redistribution rights.
- Strengthen reproducibility, tests, and operational safeguards.

## Closing line

“Scout isn't a smaller version of a finished assistant. It's an experiment in what we choose to teach a model, what we preserve as it grows, and how we measure the voice that emerges.”

## Questions to prepare for

**Is Scout conscious?** We don't have evidence that establishes that. Interiority is the motivating question, not a demonstrated property.

**Why not fine-tune a large existing model?** That is a useful alternative, but Scout explores staged development in a small model whose training and architecture we control.

**Does freezing eliminate forgetting?** It preserves frozen weights. Upper modules and any unfrozen shared components can still change overall behavior; that needs testing.

**How do you measure progress?** Training/validation loss plus repeated qualitative prompts and targeted behavioral evaluations. Loss alone doesn't measure character or presence.

**What has actually been verified?** The Python server starts, the dependency checker passes in the repaired environment, and a named Sol conversation streamed and persisted a Scout response. The full test suite has not been rerun since the environment repair.

**What is the biggest limitation?** Limited capacity and training data, imperfect coherence, and the difficulty of separating learned conversational style from deeper capabilities.
