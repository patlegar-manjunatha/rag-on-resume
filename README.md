# Resume RAG Chatbot 
Live App : [Open Streamlit App](https://rag-on-resume.streamlit.app/)


A simple RAG-based chatbot that answers questions using resume data.

## Features

- Resume PDF text extraction
- Chunking structured resume sections
- Hugging Face embeddings generation
- FAISS vector search
- LLM-based answer generation
- Streamlit chat interface

---

## Tech Stack

- Python
- Streamlit
- FAISS
- Hugging Face Inference Providers embeddings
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
HF_TOKEN=your_hugging_face_token
GROQ_API_KEY=your_key
```

Create a Hugging Face fine-grained token with **Make calls to Inference Providers** permission at https://huggingface.co/settings/tokens and a Groq key at https://console.groq.com/keys. The HF account must have available inference credits or an eligible billing plan.

Embeddings use `Qwen/Qwen3-Embedding-8B` through Hugging Face. Chat uses `openai/gpt-oss-20b` through Groq only (no OpenAI account or credits required).

### Run the app

```bash
streamlit run streamlit_app.py
```

### Deploy on Streamlit Community Cloud

Push the repository contents to GitHub. At https://share.streamlit.io/ select the repository, branch `main` and entrypoint `streamlit_app.py`. For a new deployment, use Python 3.12 if available. In Advanced settings > Secrets (or Settings > Secrets on an existing app), enter:

```toml
HF_TOKEN = "your_hugging_face_token"
GROQ_API_KEY = "your_groq_api_key"
```

Save and deploy (or reboot the existing app after pushing the changes). Never commit actual API keys, `.env` or `.streamlit/secrets.toml` to GitHub. Both providers have usage limits; hosted inference is not unlimited. The resume chunks and user queries are sent to Hugging Face, and retrieved context and conversation messages to Groq.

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
