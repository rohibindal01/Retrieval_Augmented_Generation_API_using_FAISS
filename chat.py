#!/usr/bin/env python3
"""
Interactive CLI chat against an already-ingested FAISS index.

Usage:
    python scripts/chat.py --load-index          # load saved index from disk
    python scripts/chat.py --file data/my.txt    # ingest a file then chat
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.rag_pipeline import RAGPipeline


def main():
    parser = argparse.ArgumentParser(description="Chat with your documents")
    parser.add_argument("--load-index", action="store_true", help="Load saved FAISS index from disk")
    parser.add_argument("--file", help="Ingest a single file before chatting")
    parser.add_argument("--top-k", type=int, default=4, help="Number of chunks to retrieve")
    args = parser.parse_args()

    rag = RAGPipeline()

    if args.load_index:
        rag.load_index()
        print("[info] Index loaded from disk.")

    if args.file:
        count = rag.ingest(args.file)
        print(f"[info] Ingested {count} chunks from '{args.file}'")

    if rag.vectorstore is None:
        print("[error] No index available. Use --load-index or --file.")
        sys.exit(1)

    print("\nRAG Chat — type 'exit' to quit\n" + "─" * 40)
    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not question:
            continue
        if question.lower() in ("exit", "quit", "q"):
            print("Goodbye!")
            break

        try:
            answer, sources = rag.query(question, top_k=args.top_k)
            print(f"\nAssistant: {answer}")
            if sources:
                print(f"\nSources: {', '.join(sources)}")
        except Exception as e:
            print(f"[error] {e}")


if __name__ == "__main__":
    main()
