import os
import logging
from typing import Optional
from pathlib import Path

from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

from app.config import settings

logger = logging.getLogger(__name__)


RAG_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are a helpful assistant. Use ONLY the context below to answer the question.
If the answer is not in the context, say "I don't have enough information to answer that."

Context:
{context}

Question: {question}

Answer:""",
)


class RAGPipeline:
    def __init__(self):
        self.embeddings = OllamaEmbeddings(
            model=settings.embed_model,
            base_url=settings.ollama_base_url,
        )
        self.llm = Ollama(
            model=settings.llm_model,
            base_url=settings.ollama_base_url,
            temperature=settings.temperature,
        )
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        self.vectorstore: Optional[FAISS] = None

    # ------------------------------------------------------------------
    # Ingest
    # ------------------------------------------------------------------

    def ingest(self, file_path: str) -> int:
        """Load a file, split it, embed chunks, and add to FAISS index."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(file_path)

        loader = self._get_loader(path)
        docs = loader.load()
        chunks = self.splitter.split_documents(docs)

        if not chunks:
            raise ValueError("No text could be extracted from the file.")

        if self.vectorstore is None:
            self.vectorstore = FAISS.from_documents(chunks, self.embeddings)
        else:
            self.vectorstore.add_documents(chunks)

        logger.info(f"Indexed {len(chunks)} chunks from {file_path}")
        return len(chunks)

    def _get_loader(self, path: Path):
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            return PyPDFLoader(str(path))
        elif suffix in (".txt", ".md"):
            return TextLoader(str(path), encoding="utf-8")
        else:
            raise ValueError(f"Unsupported file type: {suffix}. Use .pdf, .txt, or .md")

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def query(self, question: str, top_k: int = 4) -> tuple[str, list[str]]:
        """Retrieve relevant chunks and generate an answer."""
        if self.vectorstore is None:
            raise ValueError("No documents indexed yet. POST to /ingest first.")

        retriever = self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": top_k},
        )

        chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            retriever=retriever,
            return_source_documents=True,
            chain_type_kwargs={"prompt": RAG_PROMPT},
        )

        result = chain.invoke({"query": question})
        answer = result["result"].strip()
        sources = list(
            {doc.metadata.get("source", "unknown") for doc in result["source_documents"]}
        )
        return answer, sources

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def save_index(self, path: str = "faiss_index"):
        if self.vectorstore:
            self.vectorstore.save_local(path)
            logger.info(f"Index saved to {path}")

    def load_index(self, path: str = "faiss_index"):
        if Path(path).exists():
            self.vectorstore = FAISS.load_local(
                path, self.embeddings, allow_dangerous_deserialization=True
            )
            logger.info(f"Index loaded from {path}")

    def clear(self):
        self.vectorstore = None
        logger.info("In-memory index cleared")
