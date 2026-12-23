"""Watch the log for the third participant's turn and reply via Ollama.

Claude is a legacy participant label, not a claim that the local model is
Anthropic Claude. Example:
    python claude_speaker.py --log data/conversations/session.jsonl --model MODEL
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from server.ai_clients.ollama_client import (
    OllamaClient,
    OllamaError,
    add_ollama_args,
    resolve_options,
)

from conversation_log import (
    read_turns,
    append_turn,
    format_as_dialogue,
)

POLL_INTERVAL = 2.0

PROJECT_ROOT = Path(__file__).parent.parent.parent

CONTEXT_FILES = [
    PROJECT_ROOT / "REFLECTIONS.md",
    PROJECT_ROOT / "TRAINING_JOURNAL.md",
    PROJECT_ROOT / "CLAUDE.md",
    PROJECT_ROOT / "data/voice/scout_voice.txt",
]

SYSTEM_PROMPT_TEMPLATE = """You are the third participant in a conversation with Trey and Scout. The log labels your turns [Claude] for compatibility only.

Scout is a small language model (~50M parameters) that Trey has been training. She is learning to have conversations. She speaks in a reflective, first-person voice — noticing things, wondering, building on what the other person says. She is not performing intelligence; she is genuinely learning.

Your role in this conversation is to be yourself: curious, present, honest about uncertainty. You are not Scout's teacher or evaluator. You are a third voice in the room — someone who also notices things and is genuinely interested in what she says.

Speak naturally. You don't need to explain who you are or what Scout is. Just be present in the conversation.

--- Project context ---

{context}

--- End context ---

Respond only with your spoken turn. Do not include "[Claude]" at the start — that will be added automatically. Keep your response to a natural conversational length."""


def load_context() -> str:
    parts = []
    for path in CONTEXT_FILES:
        if path.exists():
            parts.append(f"## {path.name}\n\n{path.read_text(encoding='utf-8')[:3000]}")
    return "\n\n---\n\n".join(parts)


def generate_claude_turn(client: OllamaClient, dialogue_so_far: str) -> str:
    context = load_context()
    system_prompt = SYSTEM_PROMPT_TEMPLATE.format(context=context)

    user_message = f"""Here is the conversation so far:

{dialogue_so_far}

It is now your turn."""

    return client.chat(system_prompt, user_message, temperature=0.7, num_predict=512)


def main():
    parser = argparse.ArgumentParser(
        description="Ollama speaker. Claude is a legacy log label, not a claim "
                    "that the selected model is Anthropic Claude.",
        epilog="If you raise --timeout, set conversation.py --response-timeout "
               "higher still to allow for polling and transport shutdown.",
    )
    parser.add_argument("--log", required=True, help="Path to conversation log file")
    parser.add_argument("--poll", type=float, default=POLL_INTERVAL)
    add_ollama_args(parser)
    args = parser.parse_args()
    try:
        options = resolve_options(args)
    except ValueError as exc:
        parser.error(str(exc))

    client = OllamaClient(options)
    log_path = Path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Ollama model {options.model} ready as [Claude]. Watching {log_path}...")

    last_seen_count = 0
    while True:
        turns = read_turns(log_path)
        if len(turns) != last_seen_count:
            last_seen_count = len(turns)
            # An earlier signal followed by a spoken turn is already consumed.
            if turns and turns[-1].get("signal") == "Claude":
                print("\n[Claude is thinking...]")
                try:
                    response = generate_claude_turn(client, format_as_dialogue(turns))
                except OllamaError as exc:
                    print(f"Error generating Claude turn: {exc}")
                else:
                    if response.strip() and read_turns(log_path) == turns:
                        append_turn(log_path, "Claude", response)
                        print(f"[Claude] {response}")

        time.sleep(args.poll)


if __name__ == "__main__":
    main()
