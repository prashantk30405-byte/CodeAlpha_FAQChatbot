"""Streamlit chat UI for the CodeAlpha FAQ Chatbot.

Run with:  streamlit run app.py
"""

import streamlit as st

from chatbot import load_chatbot

st.set_page_config(page_title="FAQ Chatbot", page_icon="🤖", layout="centered")

st.title("🤖 FAQ Chatbot")
st.caption(
    "CodeAlpha Artificial Intelligence Internship — Task 2 · "
    "Ask about AI, machine learning, NLP, computer vision, or the internship."
)


@st.cache_resource
def get_bot():
    return load_chatbot()


bot = get_bot()

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hello! 👋 Ask me a question about Artificial Intelligence.",
        }
    ]

SUGGESTIONS = [
    "What is artificial intelligence?",
    "How does this chatbot work?",
    "What is TF-IDF?",
    "How do I start learning AI as a beginner?",
    "How do I submit my CodeAlpha project?",
]

st.write("Try one of these:")
columns = st.columns(len(SUGGESTIONS))
clicked = None
for column, suggestion in zip(columns, SUGGESTIONS):
    if column.button(suggestion, use_container_width=True):
        clicked = suggestion

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Ask a question…") or clicked

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    reply = bot.answer(question)
    answer_text = reply.answer
    if reply.matched_question:
        answer_text += (
            f"\n\n*Matched FAQ: “{reply.matched_question}” · "
            f"confidence {reply.confidence:.0%}*"
        )

    st.session_state.messages.append({"role": "assistant", "content": answer_text})
    with st.chat_message("assistant"):
        st.markdown(answer_text)
