# Resume RAG Chatbot

Live App: [Open Streamlit App](https://rag-on-resume.streamlit.app/)

A retrieval-augmented chatbot that answers questions using resume data.

## Features

- Extracts text from the resume PDF
- Splits resume text into searchable chunks
- Creates local embeddings with Hugging Face Sentence Transformers
- Searches embeddings with FAISS
- Generates answers with Groq
- Provides a Streamlit chat interface

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure Groq

Create a Groq API key in the Groq console. Copy `.env.example` to `.env` and set your key:

```env
GROQ_API_KEY=your_groq_key
```

The Hugging Face model used for embeddings is public and runs locally, so you do not need an OpenAI key or a Hugging Face token. The model downloads the first time the app starts; the first startup can take longer and requires internet access.

For Streamlit Community Cloud, add only the Groq key under **App settings > Secrets**:

```toml
GROQ_API_KEY = "your_groq_key"
```

### 3. Run the app

```bash
streamlit run streamlit_app.py
```

Ensure `data/resume.pdf` exists in the repository and contains selectable/extractable text.

## How It Works

1. The app extracts text from `data/resume.pdf`.
2. The text is split into chunks.
3. `sentence-transformers/all-MiniLM-L6-v2` creates normalized embeddings locally.
4. FAISS retrieves relevant resume chunks for each question.
5. Groq generates an answer using the retrieved context.

## Sample Questions

- Tell me about your projects
- What are my skills?
- What certifications do I have?
- What am I currently working on?
