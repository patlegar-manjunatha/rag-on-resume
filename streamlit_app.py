import os
import streamlit as st
from main import generate_chat_response, build_resume_index

# page config
st.set_page_config(
    page_title="Resume RAG Chatbot",
    layout="centered"
)

st.title("Resume RAG Chatbot")
st.caption("simple rag chatbot using groq + hugging face embeddings")

# Streamlit Cloud secrets take precedence over a local .env file.
try:
    for key in ("HF_TOKEN", "GROQ_API_KEY"):
        if key in st.secrets:
            os.environ[key] = str(st.secrets[key])
except FileNotFoundError:
    pass  # Local development can use .env instead.


@st.cache_resource(show_spinner=False)
def load_index():
    return build_resume_index()


try:
    with st.spinner("loading resume..."):
        vector_index, resume_chunks = load_index()
except RuntimeError as e:
    st.error(str(e))
    st.stop()

# storing chats
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


user_input = st.chat_input("ask something about the resume...")

if user_input:
    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })

    with st.chat_message("user"):
        st.markdown(user_input)

    # assistant response
    with st.chat_message("assistant"):
        with st.spinner("thinking..."):
            try:
                response = generate_chat_response(
                    user_input=user_input,
                    chat_history=st.session_state.messages,
                    index=vector_index,
                    chunks=resume_chunks
                )
            except RuntimeError as e:
                response = str(e)
            except Exception:
                response = "some issue happened"
            st.markdown(response)

    # storing response
    st.session_state.messages.append({
        "role": "assistant",
        "content": response
    })
