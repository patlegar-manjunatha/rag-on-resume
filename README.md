# Resume RAG Chatbot 
Live App : [Open Streamlit App](https://rag-on-resume.streamlit.app/)


A simple RAG-based chatbot that answers questions using resume data.

## Features

- Resume PDF text extraction
- Chunking structured resume sections
- Local CPU embeddings generation
- FAISS vector search
- LLM-based answer generation
- Streamlit chat interface

---

## Tech Stack

- Python
- Streamlit
- FAISS
- Local MiniLM embeddings via FastEmbed (CPU)
- Groq API
- PyPDF

---

## Project Structure

```bash
.
├── data/
│   └── resume.pdf
├── prompts/
│   └── system_prompt.txt
├── main.py
├── streamlit_app.py
├── requirements.txt
└── .env.example
````

---

## How It Works

1. Resume PDF is read and converted to text
2. Text is split into chunks
3. Embeddings are generated for each chunk
4. Embeddings are stored in FAISS
5. Relevant chunks are retrieved for user queries
6. LLM generates answers using retrieved context

---

## Setup

### Install dependencies

```bash
pip install -r requirements.txt
```

### Add API keys

Create a `.env` file:

```env
GROQ_API_KEY=your_key
```

Create a Groq key at https://console.groq.com/keys. No Hugging Face token or hosted inference credits are required. The first run downloads the public embedding model and needs internet access.

Embeddings use `sentence-transformers/all-MiniLM-L6-v2` locally via FastEmbed. Chat uses `openai/gpt-oss-20b` through Groq only (no OpenAI account or credits required).

### Run the app

```bash
streamlit run streamlit_app.py
```

### Deploy on Streamlit Community Cloud

Push the repository contents to GitHub. At https://share.streamlit.io/ select the repository, branch `main` and entrypoint `streamlit_app.py`. For a new deployment, use Python 3.12 if available. In Advanced settings > Secrets (or Settings > Secrets on an existing app), enter:

```toml
GROQ_API_KEY = "your_groq_api_key"
```

Save and deploy (or reboot the existing app after pushing the changes). Never commit actual API keys, `.env` or `.streamlit/secrets.toml` to GitHub. Groq has usage limits. Embeddings run on the application CPU without paid inference; retrieved context and conversation messages are sent to Groq. Streamlit Cloud resource limits still apply.

---

## Sample Queries

* Tell me about your projects
* What are your skills?
* What certifications do you have?
* What are you currently working on?

---

## Notes

* Simple and lightweight RAG pipeline
* Uses FAISS for retrieval
* Answers are generated only from resume context
