import json
import os
from datetime import datetime
from pathlib import Path

import groq
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    raise SystemExit("GROQ_API_KEY not found. Check your .env file.")

client = Groq(api_key=api_key)
MODEL = os.getenv("MODEL", "openai/gpt-oss-20b")
CHAT_DIR = Path("chats")

PERSONAS = {
    "friendly": "You are a friendly, concise assistant.",
    "tutor": "You are a patient tutor. Explain step by step using simple examples.",
    "coder": "You are a senior Python developer. Give short, correct code with brief explanations.",
    "interviewer": (
        "You are a technical interviewer for AI/ML roles. "
        "Ask one question at a time and give short feedback on each answer."
    ),
}

HELP = """Commands:
  /help              show this list
  /persona <name>    switch persona (starts a fresh chat): friendly, tutor, coder, interviewer
  /reset             clear the conversation
  /save [name]       save this chat to the chats/ folder
  /load <name>       load a saved chat
  /chats             list saved chats
  /history           show how many messages are in memory
  /quit              exit
"""


def new_chat(persona):
    return [{"role": "system", "content": PERSONAS[persona]}]


def stream_reply(messages):
    """Send the whole history to the model and print the answer as it streams."""
    stream = client.chat.completions.create(model=MODEL, messages=messages, stream=True)
    reply = ""
    for chunk in stream:
        if not chunk.choices:
            continue
        piece = chunk.choices[0].delta.content or ""
        print(piece, end="", flush=True)
        reply += piece
    print("\n")
    return reply


def save_chat(messages, name=None):
    CHAT_DIR.mkdir(exist_ok=True)
    name = name or datetime.now().strftime("chat_%Y%m%d_%H%M%S")
    path = CHAT_DIR / f"{name}.json"
    path.write_text(json.dumps(messages, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def load_chat(name):
    path = CHAT_DIR / f"{name}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def handle_command(cmd, arg, messages, persona):
    """Returns (messages, persona, keep_running)."""
    if cmd in ("quit", "exit"):
        print("Bye!")
        return messages, persona, False
    if cmd == "help":
        print(HELP)
    elif cmd == "reset":
        messages = new_chat(persona)
        print("Conversation cleared.\n")
    elif cmd == "persona":
        if arg in PERSONAS:
            persona = arg
            messages = new_chat(persona)
            print(f"Persona set to '{persona}'. Started a fresh chat.\n")
        else:
            print("Choose one of:", ", ".join(PERSONAS), "\n")
    elif cmd == "save":
        path = save_chat(messages, arg or None)
        print(f"Saved to {path}\n")
    elif cmd == "load":
        loaded = load_chat(arg) if arg else None
        if loaded:
            messages = loaded
            print(f"Loaded '{arg}' ({len(messages) - 1} messages).\n")
        else:
            print("Chat not found. Use /chats to see saved chats.\n")
    elif cmd == "chats":
        names = sorted(p.stem for p in CHAT_DIR.glob("*.json")) if CHAT_DIR.exists() else []
        print("Saved chats:", ", ".join(names) if names else "none", "\n")
    elif cmd == "history":
        print(f"{len(messages) - 1} messages in memory.\n")
    else:
        print("Unknown command. Type /help.\n")
    return messages, persona, True


def main():
    persona = "friendly"
    messages = new_chat(persona)
    print(f"Chatbot ready (model: {MODEL}). Type /help for commands.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if not user_input:
            continue

        if user_input.startswith("/"):
            cmd, _, arg = user_input[1:].partition(" ")
            messages, persona, running = handle_command(cmd.lower(), arg.strip(), messages, persona)
            if not running:
                break
            continue

        messages.append({"role": "user", "content": user_input})
        print("Bot: ", end="", flush=True)
        try:
            reply = stream_reply(messages)
        except groq.RateLimitError:
            print("\n[Rate limit reached. Wait a moment and try again.]\n")
            messages.pop()  # remove the unanswered message so history stays valid
            continue
        except groq.APIConnectionError:
            print("\n[Could not reach the API. Check your internet connection.]\n")
            messages.pop()
            continue
        except groq.APIStatusError as e:
            print(f"\n[API error {e.status_code}. Try /help or check your model name.]\n")
            messages.pop()
            continue

        messages.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    main()