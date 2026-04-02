"""
Tests for RAG pipeline and FastAPI endpoints.

Run:  pytest tests/ -v
"""

import os
import tempfile
import pytest
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_txt(tmp_path):
    f = tmp_path / "sample.txt"
    f.write_text(
        "FastAPI is a modern Python web framework.\n"
        "FAISS is a library for efficient similarity search.\n"
        "Ollama lets you run LLMs locally on your machine.\n"
    )
    return str(f)


@pytest.fixture
def mock_embeddings():
    """Return a fake embeddings object that doesn't call Ollama."""
    with patch("app.rag_pipeline.OllamaEmbeddings") as MockEmb:
        instance = MockEmb.return_value
        # embed_documents returns a list of vectors (dim=4 for speed)
        instance.embed_documents.return_value = [[0.1, 0.2, 0.3, 0.4]] * 10
        instance.embed_query.return_value = [0.1, 0.2, 0.3, 0.4]
        yield instance


@pytest.fixture
def mock_llm():
    with patch("app.rag_pipeline.Ollama") as MockLLM:
        instance = MockLLM.return_value
        instance.invoke.return_value = "Mocked answer from LLM."
        yield instance


# ---------------------------------------------------------------------------
# RAGPipeline unit tests
# ---------------------------------------------------------------------------

class TestRAGPipeline:
    def test_ingest_txt(self, sample_txt, mock_embeddings, mock_llm):
        from app.rag_pipeline import RAGPipeline
        rag = RAGPipeline()
        count = rag.ingest(sample_txt)
        assert count > 0

    def test_ingest_missing_file(self, mock_embeddings, mock_llm):
        from app.rag_pipeline import RAGPipeline
        rag = RAGPipeline()
        with pytest.raises(FileNotFoundError):
            rag.ingest("/nonexistent/path/file.txt")

    def test_ingest_unsupported_type(self, tmp_path, mock_embeddings, mock_llm):
        from app.rag_pipeline import RAGPipeline
        f = tmp_path / "file.csv"
        f.write_text("col1,col2\n1,2")
        rag = RAGPipeline()
        with pytest.raises(ValueError, match="Unsupported file type"):
            rag.ingest(str(f))

    def test_query_without_index_raises(self, mock_embeddings, mock_llm):
        from app.rag_pipeline import RAGPipeline
        rag = RAGPipeline()
        with pytest.raises(ValueError, match="No documents indexed"):
            rag.query("anything")

    def test_clear_resets_index(self, sample_txt, mock_embeddings, mock_llm):
        from app.rag_pipeline import RAGPipeline
        rag = RAGPipeline()
        rag.ingest(sample_txt)
        assert rag.vectorstore is not None
        rag.clear()
        assert rag.vectorstore is None


# ---------------------------------------------------------------------------
# FastAPI endpoint tests
# ---------------------------------------------------------------------------

@pytest.fixture
def client(mock_embeddings, mock_llm):
    from app.main import app, rag
    return TestClient(app)


class TestAPI:
    def test_health(self, client):
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"

    def test_ingest_file_not_found(self, client):
        r = client.post("/ingest", json={"file_path": "/no/such/file.txt"})
        assert r.status_code == 404

    def test_query_no_index(self, client):
        # Clear index first
        client.delete("/index")
        r = client.post("/query", json={"question": "What is FastAPI?"})
        assert r.status_code == 400

    def test_ingest_and_query(self, client, sample_txt, mock_llm):
        # Ingest
        r = client.post("/ingest", json={"file_path": sample_txt})
        assert r.status_code == 200
        assert "chunks" in r.json()["message"]

        # Query — patch the chain result
        with patch("app.rag_pipeline.RetrievalQA.from_chain_type") as mock_chain_cls:
            chain_instance = MagicMock()
            chain_instance.invoke.return_value = {
                "result": "FastAPI is a modern Python web framework.",
                "source_documents": [
                    MagicMock(metadata={"source": sample_txt})
                ],
            }
            mock_chain_cls.return_value = chain_instance

            r = client.post("/query", json={"question": "What is FastAPI?"})
            assert r.status_code == 200
            data = r.json()
            assert "answer" in data
            assert isinstance(data["sources"], list)

    def test_clear_index(self, client):
        r = client.delete("/index")
        assert r.status_code == 200
