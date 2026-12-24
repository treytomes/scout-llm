# Presentation demo checklist

## Before presenting

- If Scout is not running, start it from the repository root with `./start.sh`.
- Open <http://127.0.0.1:8000/> in a browser. Reuse a running instance rather than starting another.
- Confirm the desired checkpoint is available; the tested exchange used `latest.pt` with modules 0 and 1.
- Open “Sol — first exchange” as a saved fallback (ID `9c38b8e2-85f4-47cc-979d-2cc9888c25c5`). Conversations are local runtime data, not necessarily included in a fresh clone.
- Save a screenshot or use the transcript in [Presentation.md](Presentation.md) if demonstrating on another machine.
- Open the architecture diagram and training dashboard in advance.
- Avoid starting training immediately before the demo; preserve resources for generation.
- Rehearse once on the actual presentation machine. Don't assume a successful server check validates every model feature.

## Live sequence

1. Explain the research question and scale before showing output.
2. Show the modular architecture.
3. Show a checkpoint/training curve, explaining what loss does and does not measure.
4. Show the saved exchange.
5. Create a new conversation with your chosen participant name.
6. Ask a short concrete prompt, such as “I saw a bird outside my window today. What would you wonder about it?”
7. Read the response as generated; distinguish observations from interpretation.

## If the live demo fails

- Switch to the saved transcript; state plainly that it is a recorded example.
- If startup fails, check `.venv/bin/python` and run `.venv/bin/python -m pip check`.
- If generation fails, inspect server output and checkpoint availability rather than repeatedly submitting the prompt.
- Keep the narrative intact: the demonstration is about an experimental developmental system, not guaranteed polished responses.
