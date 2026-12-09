# Resume RAG Chatbot

Live App: [Open Streamlit App](https://rag-on-resume.streamlit.app/)

A simple RAG-based chatbot that answers questions using resume data.

## Features

- Resume PDF text extraction
- Heading-aware resume chunking with a text-chunk fallback
- OpenAI embeddings generation
- FAISS vector search
- Groq LLM answer generation
- Streamlit chat interface

## Tech Stack

- Python
- Streamlit
- FAISS
- OpenAI Embeddings
- Groq API
- PyPDF

## Setup

### Install dependencies

```bash
pip install -r requirements.txt
```

### Configure API keys locally

Copy `.env.example` to `.env`:

```bash
cp .env.example .env
```

Then add valid values:

```env
OPENAI_API_KEY=your_openai_key
GROQ_API_KEY=your_groq_key
```

For Streamlit Community Cloud, add the same keys under **App settings > Secrets**:

```toml
OPENAI_API_KEY = "your_openai_key"
GROQ_API_KEY = "your_groq_key"
```

### Run the app

```bash
streamlit run streamlit_app.py
```

## How It Works

1. The resume PDF is read and converted to text.
2. Text is split into heading-based or fallback chunks.
3. OpenAI creates embeddings for each chunk.
4. Embeddings are stored in FAISS.
5. Relevant chunks are retrieved for user queries.
6. Groq generates a grounded answer using those chunks.

## Sample Queries

- Tell me about your projects
- What are your skills?
- What certifications do you have?
- What are you currently working on?
