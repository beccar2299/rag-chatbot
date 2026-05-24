# RAG Chatbot 🤖

A conversational AI chatbot that answers questions about your own documents using Retrieval-Augmented Generation (RAG) and the Claude API.

## What it does

Upload any PDF and ask questions about it in plain English. The chatbot retrieves the most relevant sections from your document and uses Claude to generate accurate, grounded answers.

## How it works

1. **Ingest** — PDFs are loaded, split into chunks, and stored as embeddings in a local ChromaDB vector database
2. **Retrieve** — when you ask a question, the most relevant chunks are found using semantic search
3. **Generate** — Claude answers your question using only the retrieved context

## Tech stack

- [Claude API](https://www.anthropic.com) — for answer generation
- [ChromaDB](https://www.trychroma.com) — local vector database
- [Sentence Transformers](https://www.sbert.net) — for text embeddings
- [PyPDF](https://pypdf.readthedocs.io) — for PDF parsing

## Setup

1. Clone the repo
```bash
   git clone https://github.com/your-username/rag-chatbot.git
   cd rag-chatbot
```

2. Create and activate a virtual environment
```bash
   python3 -m venv venv
   source venv/bin/activate
```

3. Install dependencies
```bash
   pip install anthropic chromadb sentence-transformers pypdf python-dotenv
```

4. Add your API key
```bash
   cp .env.example .env
   # then add your Anthropic API key to .env
```

5. Add PDFs to the `docs/` folder, then ingest them
```bash
   python3 ingest.py
```

6. Start chatting!
```bash
   python3 chatbot.py
```

## Project structure