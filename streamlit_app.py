import streamlit as st

from main import (
    generate_chat_response,
    initialization_error,
    resume_chunks,
    vector_index,
)

# Page configuration
st.set_page_config(
    page_title="Resume RAG Chatbot",
    layout="centered",
)

st.title("Resume RAG Chatbot")
st.caption("Simple RAG chatbot using Groq and OpenAI embeddings")

# Store chat messages
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Show a clear startup/configuration warning instead of an unusable assistant.
if vector_index is None:
    detail = initialization_error or "The resume search index is not ready."
    st.warning(detail)

user_input = st.chat_input("Ask something about the resume...")

if user_input:
    st.session_state.messages.append({
        "role": "user",
        "content": user_input,
    })

    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            # The user message was just appended, so pass only previous chat history.
            response = generate_chat_response(
                user_input=user_input,
                chat_history=st.session_state.messages[:-1],
                index=vector_index,
                chunks=resume_chunks,
            )
            st.markdown(response)

    st.session_state.messages.append({
        "role": "assistant",
        "content": response,
    })
