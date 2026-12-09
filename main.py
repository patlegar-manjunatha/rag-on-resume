import os
import faiss
import numpy as np
from pypdf import PdfReader
from dotenv import load_dotenv
from openai import OpenAI
from groq import Groq

# Loading environment variables
load_dotenv()
openai_api_key = os.getenv("OPENAI_API_KEY")
groq_api_key = os.getenv("GROQ_API_KEY")

# OpenAI client for embeddings
try:
    embedding_client = OpenAI(api_key=openai_api_key)
except Exception as e:
    print("embedding client issue:", e)
    embedding_client = None

# Groq client for chatting
try:
    groq_client = Groq(api_key=groq_api_key)
except Exception as e:
    print("groq client issue:", e)
    groq_client = None

# Loading prompt
try:
    with open("prompts/system_prompt.txt", "r", encoding="utf-8") as p:
        SYSTEM_PROMPT = p.read()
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
    headings = [
        "THE JOURNEY & PROFESSIONAL PHILOSOPHY",
        "PROFESSIONAL STRENGTHS",
        "AREAS FOR GROWTH & CONTINUOUS LEARNING",
        "ACADEMIC INTERNSHIPS",
        "PROJECT PORTFOLIO",
        "CURRENT FOCUS & ACTIV E BUILDS",
        "EDUCATION",
        "CERTIFICATIONS",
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


def make_embeddings(chunks):
    all_embeddings = []
    if not chunks:
        return all_embeddings
    if embedding_client is None:
        print("embedding client is not configured")
        return all_embeddings

    for chunk in chunks:
        try:
            response = embedding_client.embeddings.create(
                model="text-embedding-3-small",
                input=chunk,
            )
            all_embeddings.append(response.data[0].embedding)
        except Exception as e:
            print("embedding failed:", e)
    return all_embeddings


def create_vector_store(embeddings):
    if not embeddings:
        raise ValueError("No embeddings were created. Check that the resume PDF contains extractable text and OPENAI_API_KEY is valid.")

    embedding_array = np.asarray(embeddings, dtype="float32")
    if embedding_array.ndim != 2 or embedding_array.shape[0] == 0 or embedding_array.shape[1] == 0:
        raise ValueError("Embeddings have an invalid shape.")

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
        query_vector = np.asarray(
            [query_embedding.data[0].embedding], dtype="float32"
        )

        k = min(top_k, index.ntotal)
        if k <= 0:
            return []

        _, indices = index.search(query_vector, k)
        return [chunks[idx] for idx in indices[0] if 0 <= idx < len(chunks)]
    except Exception as e:
        print("retrieval issue:", e)
        return []


def generate_chat_response(user_input, chat_history, index, chunks):
    if index is None:
        return "The resume search index is not ready. Check the resume PDF and API configuration."
    if groq_client is None:
        return "GROQ_API_KEY is not configured."

    try:
        retrieved_chunks = retrieve_chunks(user_input, index, chunks)
        context = "\n\n".join(retrieved_chunks)
        if not context:
            return "I could not find relevant resume information because the search index is unavailable."

        messages = [{
            "role": "system",
            "content": f"{SYSTEM_PROMPT}\n\nResume Context:\n{context}",
        }]

        for msg in chat_history:
            messages.append({"role": msg["role"], "content": msg["content"]})

        messages.append({"role": "user", "content": user_input})

        response = groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=messages,
            temperature=0.4,
        )
        return response.choices[0].message.content
    except Exception as e:
        print("error generating chat response:", e)
        return "An error happened while generating the answer."


# Initialize the RAG index at startup.
resume_chunks = []
vector_index = None
initialization_error = None

try:
    resume_text = load_resume_pdf("data/resume.pdf")
    resume_chunks = make_chunks(resume_text)
    if not resume_chunks:
        raise ValueError("No text could be extracted from data/resume.pdf.")

    chunk_embeddings = make_embeddings(resume_chunks)
    vector_index = create_vector_store(chunk_embeddings)
except Exception as e:
    initialization_error = str(e)
    print("initialization error:", initialization_error)
