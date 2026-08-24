# ============================================================
# PART 3 — SENTENCE CHUNKING + FAISS VECTOR INDEX
# ============================================================

import os
import json
import re

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from src.part3.kb.policy_documents import POLICY_DOCUMENTS


INDEX_DIR = "src/part3/index"
INDEX_FILE = os.path.join(INDEX_DIR, "policy.index")
METADATA_FILE = os.path.join(INDEX_DIR, "metadata.json")

EMBEDDING_MODEL = "all-MiniLM-L6-v2"


def split_into_sentences(text):
    """Split each policy document into sentence-level chunks."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    return [sentence.strip() for sentence in sentences if sentence.strip()]


def build_chunks():
    """Create sentence chunks while retaining parent document IDs."""

    chunks = []

    for document in POLICY_DOCUMENTS:

        sentences = split_into_sentences(document["text"])

        for sentence_number, sentence in enumerate(sentences):

            chunks.append({
                "chunk_id": f"{document['id']}_CH{sentence_number + 1}",
                "document_id": document["id"],
                "title": document["title"],
                "text": sentence,
            })

    return chunks


def main():

    print("=" * 60)
    print("PART 3 — BUILDING POLICY VECTOR INDEX")
    print("=" * 60)

    os.makedirs(INDEX_DIR, exist_ok=True)

    # --------------------------------------------------------
    # 1. Sentence-level chunks
    # --------------------------------------------------------

    chunks = build_chunks()

    print(f"\nPolicy documents: {len(POLICY_DOCUMENTS)}")
    print(f"Sentence chunks: {len(chunks)}")

    # --------------------------------------------------------
    # 2. Load local embedding model
    # --------------------------------------------------------

    print("\nLoading embedding model...")
    print(f"Model: {EMBEDDING_MODEL}")

    model = SentenceTransformer(EMBEDDING_MODEL)

    # --------------------------------------------------------
    # 3. Generate embeddings
    # --------------------------------------------------------

    texts = [chunk["text"] for chunk in chunks]

    print("\nGenerating embeddings...")

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    embeddings = embeddings.astype("float32")

    print("Embedding shape:", embeddings.shape)

    # --------------------------------------------------------
    # 4. Build FAISS index
    # --------------------------------------------------------

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    print("FAISS vectors:", index.ntotal)

    # --------------------------------------------------------
    # 5. Save index
    # --------------------------------------------------------

    faiss.write_index(index, INDEX_FILE)

    with open(METADATA_FILE, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2, ensure_ascii=False)

    print("\nIndex saved:")
    print(INDEX_FILE)

    print("\nMetadata saved:")
    print(METADATA_FILE)

    print("\n" + "=" * 60)
    print("VECTOR INDEX BUILD COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()