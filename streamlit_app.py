import streamlit as st

from main import (
    generate_chat_response,
    initialization_error,
    resume_chunks,
    vector_index,
)

st.set_page_config(
    page_title="Resume RAG Chatbot",
    layout="centered",
)

st.title("Resume RAG Chatbot")
st.caption("Local Hugging Face embeddings with Groq-powered answers")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if vector_index is None:
    st.warning(
        "The resume search index could not be initialized. "
        "Check that data/resume.pdf is present and review the app logs."
    )
    if initialization_error:
        st.caption(f"Startup detail: {initialization_error}")

user_input = st.chat_input("Ask something about the resume...")
if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = generate_chat_response(
                user_input=user_input,
                # Current question is separately appended in generate_chat_response.
                chat_history=st.session_state.messages[:-1],
                index=vector_index,
                chunks=resume_chunks,
            )
            st.markdown(response)

    st.session_state.messages.append({"role": "assistant", "content": response})
