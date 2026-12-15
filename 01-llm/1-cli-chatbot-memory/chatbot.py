import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    raise SystemExit("GROQ_API_KEY not found. Check your .env file.")

client = Groq(api_key=api_key)

MODEL = "openai/gpt-oss-20b"
SYSTEM_PROMPT = "You are a friendly, concise assistant."


def main():
    # This list IS the chatbot's memory: every message is added to it
    # and the whole list is sent to the model on each turn.
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    print("Chatbot ready. Type 'quit' to exit.\n")

    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit"):
            print("Bye!")
            break

        messages.append({"role": "user", "content": user_input})

        print("Bot: ", end="", flush=True)
        stream = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            stream=True,
        )

        reply = ""
        for chunk in stream:
            piece = chunk.choices[0].delta.content or ""
            print(piece, end="", flush=True)
            reply += piece
        print("\n")

        messages.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    main()
