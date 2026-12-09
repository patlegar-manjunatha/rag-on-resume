import os
from pathlib import Path

import faiss
import numpy as np
from dotenv import load_dotenv
from groq import Groq
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Load local .env values; on Streamlit Community Cloud, use App Settings > Secrets.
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


groq_api_key = get_secret("GROQ_API_KEY")
groq_client = None
if groq_api_key:
    try:
        groq_client = Groq(api_key=groq_api_key)
    except Exception as e:
        print("groq client issue:", e)
else:
    print("GROQ_API_KEY is not configured")

# Load the candidate behavior prompt.
try:
    prompt_path = BASE_DIR / "prompts" / "system_prompt.txt"
    with prompt_path.open("r", encoding="utf-8") as prompt_file:
        SYSTEM_PROMPT = prompt_file.read()
except Exception as e:
    print("prompt loading issue:", e)
    SYSTEM_PROMPT = "You are a helpful resume chatbot. Answer using only the supplied resume context."

# Model gets downloaded from Hugging Face the first time the app starts.
_embedding_model = None


def get_embedding_model():
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME, device="cpu")
    return _embedding_model


def load_resume_pdf(pdf_path):
    """Extract text from each page of the resume PDF."""
    text = ""
    try:
        reader = PdfReader(str(pdf_path))
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
    except Exception as e:
        print("pdf reading error:", e)
    return text


def make_chunks(text):
    """Split resume text by section headings, falling back to bounded chunks."""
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

    chunks = [item for item in chunks if item]
    # PDFs can extract headings with different line breaks; don't leave an entire
    # long resume as a single vector in that case.
    if len(chunks) <= 1:
        clean_text = " ".join(text.split())
        chunk_size, overlap = 1000, 150
        chunks = []
        start = 0
        while start < len(clean_text):
            end = min(start + chunk_size, len(clean_text))
            chunks.append(clean_text[start:end].strip())
            if end == len(clean_text):
                break
            start = end - overlap

    return chunks


def make_embeddings(texts):
    """Embed resume chunks locally; no OpenAI or Hugging Face API key is needed."""
    if not texts:
        raise ValueError("No resume text chunks were created.")

    embeddings = get_embedding_model().encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    embeddings = np.asarray(embeddings, dtype="float32")
    if embeddings.ndim != 2 or embeddings.shape[0] != len(texts) or embeddings.shape[1] == 0:
        raise ValueError("The embedding model returned an invalid embedding array.")
    return embeddings


def create_vector_store(embeddings):
    if embeddings is None:
        raise ValueError("No embeddings were created. Check the resume PDF.")

    embedding_array = np.asarray(embeddings, dtype="float32")
    if embedding_array.ndim != 2 or embedding_array.shape[0] == 0 or embedding_array.shape[1] == 0:
        raise ValueError("Embeddings are empty or have an invalid shape.")

    # Embeddings are normalized, so L2 distance gives the same ranking as cosine similarity.
    index = faiss.IndexFlatL2(embedding_array.shape[1])
    index.add(embedding_array)
    return index


def retrieve_chunks(user_query, index, chunks, top_k=3):
    if index is None or not chunks:
        return []

    try:
        query_vector = make_embeddings([user_query])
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
        return "The resume search index is not ready. Check the resume PDF and application logs."
    if groq_client is None:
        return "GROQ_API_KEY is not configured. Add it in Streamlit Secrets or your local .env file."
    if not user_input or not user_input.strip():
        return "Please enter a question."

    retrieved_chunks = retrieve_chunks(user_input, index, chunks)
    if not retrieved_chunks:
        return "I could not retrieve relevant resume information. Please try again."

    messages = [{
        "role": "system",
        "content": f"{SYSTEM_PROMPT}\n\nResume Context:\n" + "\n\n".join(retrieved_chunks),
    }]
    for msg in chat_history:
        role = msg.get("role")
        content = msg.get("content")
        if role in ("user", "assistant") and content:
            messages.append({"role": role, "content": content})
    messages.append({"role": "user", "content": user_input})

    try:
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


# Build the index once when this module is loaded by Streamlit.
resume_chunks = []
vector_index = None
initialization_error = None
try:
    resume_path = BASE_DIR / "data" / "resume.pdf"
    resume_text = load_resume_pdf(resume_path)
    resume_chunks = make_chunks(resume_text)
    if not resume_chunks:
        raise ValueError("No text could be extracted from data/resume.pdf.")
    vector_index = create_vector_store(make_embeddings(resume_chunks))
except Exception as e:
    initialization_error = str(e)
    print("initialization error:", initialization_error)
