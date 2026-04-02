from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from app.rag_pipeline import RAGPipeline
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="RAG API",
    description="ISS + OllamaRetrieval-Augmented Generation API using FA",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

rag = RAGPipeline()


class QueryRequest(BaseModel):
    question: str
    top_k: int = 4


class IngestRequest(BaseModel):
    file_path: str


class QueryResponse(BaseModel):
    answer: str
    sources: list[str]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ingest")
def ingest(request: IngestRequest):
    """Load and index a document (PDF or TXT) into FAISS."""
    try:
        count = rag.ingest(request.file_path)
        return {"message": f"Indexed {count} chunks from '{request.file_path}'"}
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"File not found: {request.file_path}")
    except Exception as e:
        logger.error(f"Ingest error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    """Ask a question against the indexed documents."""
    try:
        answer, sources = rag.query(request.question, top_k=request.top_k)
        return QueryResponse(answer=answer, sources=sources)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Query error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/index")
def clear_index():
    """Clear the in-memory FAISS index."""
    rag.clear()
    return {"message": "Index cleared"}
