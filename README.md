# 🔍 RAG Project — FastAPI + FAISS + Ollama

A production-ready **Retrieval-Augmented Generation (RAG)** pipeline that runs entirely **locally** — no cloud API keys needed.

| Component | Choice |
|-----------|--------|
| **API** | FastAPI |
| **Orchestration** | LangChain |
| **Vector Store** | FAISS (in-memory + optional disk) |
| **LLM + Embeddings** | Ollama (local) |

---

## 🗂️ Project Structure

```
rag-project/
├── app/
│   ├── main.py          # FastAPI routes
│   ├── rag_pipeline.py  # Ingest → embed → retrieve → generate
│   └── config.py        # Settings via .env
├── scripts/
│   ├── ingest_docs.py   # Bulk-ingest CLI
│   └── chat.py          # Interactive CLI chat
├── tests/
│   └── test_rag.py      # Pytest suite (mocked, no Ollama needed)
├── data/                # Drop your documents here
├── .env.example
├── requirements.txt
└── README.md
```

---

## ⚡ Quick Start

### 1. Install Ollama & pull models

```bash
ollama pull llama3
ollama pull nomic-embed-text
```

### 2. Clone & set up

```bash
git clone https://github.com/<your-username>/rag-project.git
cd rag-project
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

### 3. Run the API

```bash
uvicorn app.main:app --reload
# → http://localhost:8000/docs
```

---

## 📡 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Health check |
| `POST` | `/ingest` | Index a document |
| `POST` | `/query` | Ask a question |
| `DELETE` | `/index` | Clear the in-memory index |

```bash
# Ingest
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{"file_path": "data/my_doc.pdf"}'

# Query
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the document about?", "top_k": 4}'
```

---

## 🛠️ CLI Scripts

```bash
# Bulk ingest all files in data/
python scripts/ingest_docs.py

# Save index to disk after ingest
python scripts/ingest_docs.py --save-index

# Interactive chat (load saved index)
python scripts/chat.py --load-index

# Ingest one file and chat
python scripts/chat.py --file data/my_doc.txt
```

---

## 🧪 Tests

```bash
pytest tests/ -v
```

All Ollama calls are mocked — no local model required for tests.

---

## ⚙️ Configuration (.env)

| Variable | Default | Description |
|----------|---------|-------------|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server |
| `LLM_MODEL` | `llama3` | Generation model |
| `EMBED_MODEL` | `nomic-embed-text` | Embedding model |
| `CHUNK_SIZE` | `512` | Chars per chunk |
| `CHUNK_OVERLAP` | `64` | Chunk overlap |
| `TEMPERATURE` | `0.0` | LLM temperature |

---

## 🔄 How It Works

```
Document (.pdf / .txt / .md)
        │
        ▼
   Text Splitting
        │
        ▼
   Ollama Embeddings  →  FAISS Index
                               │
         User Question         │
               └──────► Similarity Search (top-k)
                                      │
                                      ▼
                               Ollama LLM + Prompt
                                      │
                                      ▼
                               Answer + Sources
```

## 📦 Supported File Types

`.txt` · `.md` · `.pdf` (text-based)

## 📄 License

MIT
