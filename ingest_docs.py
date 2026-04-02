#!/usr/bin/env python3
"""
Bulk-ingest all .txt, .md, and .pdf files from the data/ directory.

Usage:
    python scripts/ingest_docs.py [--data-dir data] [--save-index]
"""

import argparse
import sys
from pathlib import Path

# Allow running from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.rag_pipeline import RAGPipeline


def main():
    parser = argparse.ArgumentParser(description="Ingest documents into FAISS index")
    parser.add_argument("--data-dir", default="data", help="Directory containing documents")
    parser.add_argument("--save-index", action="store_true", help="Persist index to disk after ingestion")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        print(f"[error] Directory '{data_dir}' does not exist.")
        sys.exit(1)

    files = list(data_dir.glob("**/*.txt")) + list(data_dir.glob("**/*.md")) + list(data_dir.glob("**/*.pdf"))
    if not files:
        print(f"[warn] No .txt / .md / .pdf files found in '{data_dir}'")
        sys.exit(0)

    rag = RAGPipeline()
    total = 0
    for f in files:
        try:
            count = rag.ingest(str(f))
            print(f"[ok] {f} → {count} chunks")
            total += count
        except Exception as e:
            print(f"[skip] {f}: {e}")

    print(f"\nDone. Total chunks indexed: {total}")

    if args.save_index:
        rag.save_index()
        print("Index saved to ./faiss_index")


if __name__ == "__main__":
    main()
