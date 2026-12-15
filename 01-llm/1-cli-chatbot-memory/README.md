##### \# CLI Chatbot with Memory

##### 

##### A terminal chatbot that streams replies from an LLM and remembers the conversation.

##### 

##### \*\*Level:\*\* Basic · \*\*Topic:\*\* LLM Fundamentals

##### 

##### \## What it does

##### \- Chats in the terminal with streaming (token by token) responses

##### \- Remembers earlier messages in the same session

##### \- Reads the API key from a `.env` file, so no secrets are in the code

##### 

##### \## What I learned

##### \- How a chat API call works (system, user, and assistant roles)

##### \- Memory is just the message list: the full history is sent to the model on every turn

##### \- How streaming works, and how to keep API keys out of Git

##### 

##### \## Example

##### 

##### ```

##### You: My name is Aiswarya and I am learning GenAI.

##### Bot: Nice to meet you, Aiswarya! How can I help you with your GenAI journey today?

##### 

##### You: What is my name and what am I learning?

##### Bot: You're Aiswarya, and you're learning Generative AI (GenAI).

##### ```

##### 

##### \## Setup

##### 

##### ```bash

##### python -m venv .venv

##### .venv\\Scripts\\activate

##### python -m pip install -r requirements.txt

##### ```

##### 

##### 1\. Get a free API key from \[console.groq.com](https://console.groq.com)

##### 2\. Copy `.env.example` to `.env` and put your key in it

##### 3\. Run:

##### 

##### ```bash

##### python chatbot.py

##### ```

##### 

##### `list\_models.py` prints the models available to your account. Model names change over time, so edit the `MODEL` line in `chatbot.py` if needed.

##### 

##### \## Limitations (and what's next)

##### \- Memory is lost when the program exits

##### \- The history grows every turn, so long chats will eventually hit the context window limit

##### \- Next step: add a sliding window and summary memory (planned in the memory strategies project)

##### 

##### \## Tech

##### Python, Groq API, python-dotenv

