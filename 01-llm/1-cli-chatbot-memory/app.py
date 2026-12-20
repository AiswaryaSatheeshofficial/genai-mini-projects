import os
import time

import streamlit as st
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
st.set_page_config(page_title="X-Ray Chatbot", page_icon="🔍", layout="wide")

api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    st.error("GROQ_API_KEY not found. Check your .env file.")
    st.stop()
client = Groq(api_key=api_key)

PERSONAS = {
    "Friendly": "You are a friendly, concise assistant.",
    "Tutor": "You are a patient tutor. Explain step by step using simple examples.",
    "Coder": "You are a senior Python developer. Give short, correct code with brief explanations.",
    "Interviewer": "You are a technical interviewer for AI/ML roles. Ask one question at a time and give short feedback on each answer.",
}


def est_tokens(text):
    # rough estimate: about 4 characters per token
    return max(1, len(text) // 4)


def update_summary(old_summary, new_msgs, model):
    """Ask the model to fold new messages into a short running summary."""
    transcript = "\n".join(f"{m['role']}: {m['content']}" for m in new_msgs)
    prompt = (
        "Update the running summary of a conversation. Keep names, facts, "
        "preferences and decisions. Be brief (max 120 words). "
        "Return only the updated summary.\n\n"
        f"Current summary:\n{old_summary or '(none)'}\n\n"
        f"New messages:\n{transcript}\n\nUpdated summary:"
    )
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )
    return (resp.choices[0].message.content or "").strip()


if "history" not in st.session_state:
    st.session_state.history = []
if "xray" not in st.session_state:
    st.session_state.xray = None
if "summary" not in st.session_state:
    st.session_state.summary = ""
if "summarized_upto" not in st.session_state:
    st.session_state.summarized_upto = 0

# ---------- Sidebar controls ----------
with st.sidebar:
    st.title("🔍 X-Ray Chatbot")
    st.caption("See what happens inside an LLM chat.")
    persona = st.selectbox("Persona (system prompt)", list(PERSONAS))
    strategy = st.radio(
        "Memory strategy",
        ["Sliding window", "Summary memory"],
        help="Sliding window drops old messages. Summary memory compresses them into a short summary.",
    )
    window = st.slider(
        "Memory window (recent messages kept word for word)", 1, 30, 10)
    temperature = st.slider("Temperature (creativity)", 0.0, 1.5, 0.7, 0.1)
    model = st.text_input("Model", os.getenv("MODEL", "openai/gpt-oss-20b"))
    if st.button("🗑️ New chat", use_container_width=True):
        st.session_state.history = []
        st.session_state.xray = None
        st.session_state.summary = ""
        st.session_state.summarized_upto = 0
        st.rerun()

system_prompt = PERSONAS[persona]
history = st.session_state.history
# messages before this index are outside the window
cutoff = max(0, len(history) - window)

chat_col, xray_col = st.columns([3, 2])

# ---------- Chat area ----------
with chat_col:
    st.subheader("💬 Chat")
    if not history:
        st.info(
            "Try this: tell the bot your name, set the memory window to 2, and chat for a few turns. "
            "Then ask for your name. Switch between Sliding window and Summary memory to compare."
        )
    for i, msg in enumerate(history):
        with st.chat_message(msg["role"]):
            if i < cutoff:
                st.markdown(
                    f"<span style='opacity:0.35'>{msg['content']}</span>", unsafe_allow_html=True)
                if strategy == "Summary memory":
                    st.caption(
                        "📝 outside the window: kept only as part of the summary")
                else:
                    st.caption(
                        "🌫️ outside the window: the bot cannot see this anymore")
            else:
                st.markdown(msg["content"])

prompt = st.chat_input("Type a message...")

if prompt:
    history.append({"role": "user", "content": prompt})
    cutoff = max(0, len(history) - window)

    summary_note = ""
    if strategy == "Summary memory":
        if cutoff > st.session_state.summarized_upto:
            with chat_col:
                with st.spinner("📝 Compressing older messages into a summary..."):
                    try:
                        st.session_state.summary = update_summary(
                            st.session_state.summary,
                            history[st.session_state.summarized_upto:cutoff],
                            model,
                        )
                        st.session_state.summarized_upto = cutoff
                    except Exception as e:
                        st.warning(f"Could not update the summary: {e}")
        if st.session_state.summary:
            summary_note = "\n\nSummary of the earlier conversation:\n" + st.session_state.summary

    sent = [{"role": "system", "content": system_prompt +
             summary_note}] + history[cutoff:]

    with chat_col:
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            start = time.time()
            timing = {}

            def token_stream():
                stream = client.chat.completions.create(
                    model=model, messages=sent, temperature=temperature, stream=True
                )
                for chunk in stream:
                    if not chunk.choices:
                        continue
                    piece = chunk.choices[0].delta.content or ""
                    if piece and "first" not in timing:
                        timing["first"] = time.time() - start
                    yield piece

            try:
                reply = st.write_stream(token_stream())
            except Exception as e:
                history.pop()  # remove the unanswered message
                st.error(f"API error: {e}")
                st.stop()

    total = time.time() - start
    history.append({"role": "assistant", "content": reply})
    st.session_state.xray = {
        "sent": sent,
        "tokens_in": sum(est_tokens(m["content"]) for m in sent),
        "tokens_out": est_tokens(reply),
        "first": timing.get("first", total),
        "total": total,
        "outside": cutoff,
        "strategy": strategy,
        "summary": st.session_state.summary if strategy == "Summary memory" else "",
    }
    st.rerun()

# ---------- X-Ray panel ----------
with xray_col:
    st.subheader("🔬 X-Ray")
    x = st.session_state.xray
    if not x:
        st.caption("Send a message to see what the model actually received.")
    else:
        c1, c2 = st.columns(2)
        c1.metric("Time to first word", f"{x['first']:.2f}s")
        c2.metric("Total time", f"{x['total']:.2f}s")
        c3, c4 = st.columns(2)
        c3.metric("Tokens in (est.)", x["tokens_in"])
        c4.metric("Tokens out (est.)", x["tokens_out"])
        st.caption(
            f"Strategy: **{x['strategy']}** · Messages outside the window: **{x['outside']}**")
        if x["strategy"] == "Summary memory":
            st.markdown("**🧠 Running summary (the bot's long-term memory):**")
            if x["summary"]:
                st.info(x["summary"])
            else:
                st.caption(
                    "Nothing summarized yet. Messages move here once they leave the window.")
        st.markdown("**What the model actually received:**")
        st.json(x["sent"], expanded=False)
