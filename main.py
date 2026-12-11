import os
import faiss
import numpy as np
from pypdf import PdfReader
from dotenv import load_dotenv
from functools import lru_cache
from fastembed import TextEmbedding
from pathlib import Path
from groq import Groq

# loading env things (local .env or Streamlit root-level secrets)
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")
LOCAL_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GROQ_CHAT_MODEL = "openai/gpt-oss-20b"  # Hosted and billed by Groq, not OpenAI.


def get_api_key(name):
    key = os.getenv(name, "").strip()
    if not key:
        raise RuntimeError(f"Missing {name}. Add it to Streamlit Secrets or your local .env.")
    return key


@lru_cache(maxsize=1)
def get_embedding_model():
    return TextEmbedding(model_name=LOCAL_EMBEDDING_MODEL, threads=2)


def get_embeddings(texts):
    """Generate embeddings locally on CPU, without an inference API."""
    try:
        vectors = np.asarray(list(get_embedding_model().embed(texts, batch_size=8)), dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(texts) or not np.isfinite(vectors).all():
            raise ValueError("Invalid vectors")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if np.any(norms == 0):
            raise ValueError("Zero embedding vector")
        return np.ascontiguousarray(vectors / norms, dtype=np.float32)
    except Exception as e:
        raise RuntimeError("Local embedding model could not load or run. Check the first-time model download, installed dependencies and available memory.") from e


# loading prompt
try:
    with open(BASE_DIR / "prompts/system_prompt.txt", "r", encoding="utf-8") as p:
        SYSTEM_PROMPT = p.read()
except Exception as e:
    print("prompt loading issue : ", e)
    SYSTEM_PROMPT = """
    You are a helpful resume chatbot.
    """


# reading pdf
def load_resume_pdf(pdf_path):
    text = ""
    
    try:
        reader = PdfReader(pdf_path)
        for page in reader.pages:
            page_text = page.extract_text()

            if page_text:
                text += page_text + "\n"
    except Exception as e:
        print("pdf reading error : ", e)
    return text

# making chunks 
def make_chunks(text):
    headings = [
        "THE JOURNEY & PROFESSIONAL PHILOSOPHY",
        "PROFESSIONAL STRENGTHS",
        "AREAS FOR GROWTH & CONTINUOUS LEARNING",
        "ACADEMIC INTERNSHIPS",
        "PROJECT PORTFOLIO",
        "CURRENT FOCUS & ACTIV E BUILDS",
        "EDUCATION",
        "CERTIFICATIONS"
    ]
    
    chunks = []
    chunk = ""
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line in headings:
            if chunk:
                chunks.append(chunk.strip())
            chunk = line
        else:
            chunk += "\n" + line
    if chunk:
        chunks.append(chunk.strip())
    return chunks

# Making embeddings (one local embedding batch)
def make_embeddings(chunks):
    if not chunks:
        raise RuntimeError("No resume text was found in data/resume.pdf.")
    return get_embeddings(chunks)


# storing to faiss
def create_vector_store(embeddings):
    embedding_array = np.array(embeddings).astype("float32")
    dimension = embedding_array.shape[1]

    index = faiss.IndexFlatL2(dimension)
    index.add(embedding_array)
    return index


# retrieving similar chunks
def retrieve_chunks(user_query, index, chunks, top_k=3):
    query_vector = get_embeddings([user_query])
    if query_vector.shape[1] != index.d:
        raise RuntimeError("Embedding dimensions changed. Reboot the app to rebuild the index.")
    distances, indices = index.search(query_vector, min(top_k, len(chunks)))
    return [chunks[idx] for idx in indices[0] if 0 <= idx < len(chunks)]

# rag response functio
def generate_chat_response(user_input, chat_history, index, chunks):
    try:
        retrieved_chunks = retrieve_chunks(user_input, index, chunks)
        context = "\n\n".join(retrieved_chunks)

        messages = [
            {
                "role": "system",
                "content": f"""
{SYSTEM_PROMPT}

Resume Context:
{context}
"""
            }
        ]

        # history
        for msg in chat_history:
            messages.append({
                "role": msg["role"],
                "content": msg["content"]
            })

        messages.append({
            "role": "user",
            "content": user_input
        })

        # groq response
        groq_client = Groq(api_key=get_api_key("GROQ_API_KEY"), timeout=60.0)
        response = groq_client.chat.completions.create(
            model=GROQ_CHAT_MODEL,
            reasoning_effort="low",
            messages=messages,
            temperature=0.4
        )

        final_answer = response.choices[0].message.content
        return final_answer

    except Exception as e:
        if isinstance(e, RuntimeError):
            raise
        status = getattr(e, "status_code", None)
        detail = f" ({status})" if status else ""
        raise RuntimeError(
            f"Groq request failed{detail}. Check GROQ_API_KEY, model access, and usage limits."
        ) from None


# loading everything (cached by Streamlit, not executed on import)
def build_resume_index():
    get_api_key("GROQ_API_KEY")
    resume_text = load_resume_pdf(BASE_DIR / "data/resume.pdf")
    resume_chunks = make_chunks(resume_text)
    chunk_embeddings = make_embeddings(resume_chunks)
    vector_index = create_vector_store(chunk_embeddings)
    return vector_index, resume_chunks
