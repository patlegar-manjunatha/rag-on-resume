import os
from pathlib import Path

import faiss
import numpy as np
from pypdf import PdfReader
from dotenv import load_dotenv
from openai import OpenAI
from groq import Groq

BASE_DIR = Path(__file__).resolve().parent

# Loading environment variables from a local .env file
load_dotenv(BASE_DIR / ".env")


def get_secret(name):
    """Get a secret from environment variables or Streamlit secrets."""
    value = os.getenv(name)
    if value:
        value = value.strip()
        if value and not value.upper().startswith("YOUR_"):
            return value

    try:
        import streamlit as st

        value = st.secrets.get(name)
        if value:
            value = str(value).strip()
            if value and not value.upper().startswith("YOUR_"):
                os.environ[name] = value
                return value
    except Exception:
        pass

    return None


openai_api_key = get_secret("OPENAI_API_KEY")
groq_api_key = get_secret("GROQ_API_KEY")

# OpenAI client for embeddings
embedding_client = None
if openai_api_key:
    try:
        embedding_client = OpenAI(api_key=openai_api_key)
    except Exception as e:
        print("embedding client issue:", e)
else:
    print("OPENAI_API_KEY is not configured")

# Groq client for chatting
groq_client = None
if groq_api_key:
    try:
        groq_client = Groq(api_key=groq_api_key)
    except Exception as e:
        print("groq client issue:", e)
else:
    print("GROQ_API_KEY is not configured")

# Loading prompt
try:
    prompt_path = BASE_DIR / "prompts" / "system_prompt.txt"
    with prompt_path.open("r", encoding="utf-8") as prompt_file:
        SYSTEM_PROMPT = prompt_file.read()
except Exception:
    SYSTEM_PROMPT = "You are a helpful resume chatbot."


def load_resume_pdf(pdf_path):
    text = ""
    try:
        reader = PdfReader(pdf_path)
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    except Exception as e:
        print("pdf reading error:", e)
    return text


def make_chunks(text):
    """Split resume text into heading-based chunks, with a fallback chunker."""
    if not text or not text.strip():
        return []

    headings = {
        "THE JOURNEY & PROFESSIONAL PHILOSOPHY",
        "PROFESSIONAL STRENGTHS",
        "AREAS FOR GROWTH & CONTINUOUS LEARNING",
        "ACADEMIC INTERNSHIPS",
        "PROJECT PORTFOLIO",
        "CURRENT FOCUS & ACTIVE BUILDS",
        "CURRENT FOCUS & ACTIV E BUILDS",
        "EDUCATION",
        "CERTIFICATIONS",
    }

    chunks = []
    chunk = ""

    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue

        normalized = " ".join(line.upper().split())
        if normalized in headings:
            if chunk:
                chunks.append(chunk.strip())
            chunk = normalized
        else:
            chunk += "\n" + line

    if chunk:
        chunks.append(chunk.strip())

    chunks = [item for item in chunks if item.strip()]

    # Some PDFs do not preserve heading lines exactly. Fall back to bounded text chunks.
    if len(chunks) <= 1:
        clean_text = " ".join(text.split())
        chunk_size = 1000
        overlap = 150
        chunks = []
        start = 0
        while start < len(clean_text):
            end = min(start + chunk_size, len(clean_text))
            chunks.append(clean_text[start:end].strip())
            if end == len(clean_text):
                break
            start = end - overlap

    return chunks


def make_embeddings(chunks):
    if not chunks:
        raise ValueError("No resume text chunks were created.")
    if embedding_client is None:
        raise ValueError("OPENAI_API_KEY is not configured.")

    all_embeddings = []
    for chunk in chunks:
        response = embedding_client.embeddings.create(
            model="text-embedding-3-small",
            input=chunk,
        )
        if not response.data or not response.data[0].embedding:
            raise ValueError("OpenAI returned an empty embedding.")
        all_embeddings.append(response.data[0].embedding)

    return all_embeddings


def create_vector_store(embeddings):
    if not embeddings:
        raise ValueError("No embeddings were created. Check the resume PDF and OPENAI_API_KEY.")

    try:
        embedding_array = np.asarray(embeddings, dtype="float32")
    except (TypeError, ValueError) as e:
        raise ValueError("Embeddings have inconsistent dimensions.") from e

    if embedding_array.ndim != 2:
        raise ValueError("Embeddings have an invalid shape.")
    if embedding_array.shape[0] == 0 or embedding_array.shape[1] == 0:
        raise ValueError("Embeddings are empty.")

    dimension = embedding_array.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embedding_array)
    return index


def retrieve_chunks(user_query, index, chunks, top_k=3):
    if index is None or not chunks:
        return []
    if embedding_client is None:
        print("retrieval issue: embedding client is not configured")
        return []

    try:
        query_embedding = embedding_client.embeddings.create(
            model="text-embedding-3-small",
            input=user_query,
        )
        if not query_embedding.data or not query_embedding.data[0].embedding:
            return []

        query_vector = np.asarray(
            [query_embedding.data[0].embedding], dtype="float32"
        )

        k = min(top_k, index.ntotal, len(chunks))
        if k <= 0:
            return []

        _, indices = index.search(query_vector, k)
        return [chunks[idx] for idx in indices[0] if 0 <= idx < len(chunks)]
    except Exception as e:
        print("retrieval issue:", e)
        return []


def generate_chat_response(user_input, chat_history, index, chunks):
    if index is None:
        return "The resume search index is not ready. Check that the resume PDF and API configuration are valid."
    if groq_client is None:
        return "GROQ_API_KEY is not configured. Add it in Streamlit Secrets or to your local .env file."
    if not user_input.strip():
        return "Please enter a question."

    try:
        retrieved_chunks = retrieve_chunks(user_input, index, chunks)
        if not retrieved_chunks:
            return "I could not retrieve relevant resume information. Please verify the API keys and try again."

        context = "\n\n".join(retrieved_chunks)
        messages = [{
            "role": "system",
            "content": f"{SYSTEM_PROMPT}\n\nResume Context:\n{context}",
        }]

        for msg in chat_history:
            role = msg.get("role")
            content = msg.get("content")
            if role in ("user", "assistant") and content:
                messages.append({"role": role, "content": content})

        messages.append({"role": "user", "content": user_input})

        response = groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=messages,
            temperature=0.4,
        )
        if not response.choices:
            return "The model returned no response. Please try again."

        answer = response.choices[0].message.content
        return answer.strip() if answer else "The model returned an empty response. Please try again."
    except Exception as e:
        print("error generating chat response:", e)
        return "An error happened while generating the answer. Please try again."


# Initialize the RAG index at startup.
resume_chunks = []
vector_index = None
initialization_error = None

try:
    resume_path = BASE_DIR / "data" / "resume.pdf"
    resume_text = load_resume_pdf(resume_path)
    resume_chunks = make_chunks(resume_text)

    if not resume_chunks:
        raise ValueError("No text could be extracted from data/resume.pdf.")

    chunk_embeddings = make_embeddings(resume_chunks)
    vector_index = create_vector_store(chunk_embeddings)
except Exception as e:
    initialization_error = str(e)
    print("initialization error:", initialization_error)
