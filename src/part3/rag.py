# ============================================================
# PART 3 — RAG RETRIEVAL
# ============================================================

import os
import json
import faiss
from sentence_transformers import SentenceTransformer


# ------------------------------------------------------------
# Paths
# ------------------------------------------------------------

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

INDEX_FILE = os.path.join(
    PROJECT_ROOT,
    "src",
    "part3",
    "index",
    "policy.index"
)

METADATA_FILE = os.path.join(
    PROJECT_ROOT,
    "src",
    "part3",
    "index",
    "metadata.json"
)

EMBEDDING_MODEL = "all-MiniLM-L6-v2"


# ------------------------------------------------------------
# Load RAG components
# ------------------------------------------------------------

print("Loading FAISS policy index...")

index = faiss.read_index(INDEX_FILE)

with open(METADATA_FILE, "r", encoding="utf-8") as f:
    metadata = json.load(f)

print(f"FAISS vectors loaded: {index.ntotal}")
print(f"Metadata chunks loaded: {len(metadata)}")


print("Loading embedding model...")

embedding_model = SentenceTransformer(
    EMBEDDING_MODEL
)

print("Embedding model loaded.")


# ------------------------------------------------------------
# Retrieval function
# ------------------------------------------------------------

def retrieve_policy(
    query: str,
    top_k: int = 3,
    min_score: float = 0.50
):
    """
    Retrieve the top-k most relevant policy chunks.
    """

    if not query or not query.strip():
        return []

    query_embedding = embedding_model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    query_embedding = query_embedding.astype("float32")

    scores, indices = index.search(
        query_embedding,
        top_k
    )

    results = []

    for score, index_id in zip(
        scores[0],
        indices[0]
    ):

                # Reject results that are not sufficiently
        # similar to the user's query.
        if float(score) < min_score:
            continue

        if index_id < 0:
            continue

        chunk = metadata[index_id]

        results.append({
            "chunk_id": chunk["chunk_id"],
            "document_id": chunk["document_id"],
            "title": chunk["title"],
            "text": chunk["text"],
            "score": round(float(score), 4)
        })

    return results


# ------------------------------------------------------------
# Simple test
# ------------------------------------------------------------

if __name__ == "__main__":

    print("\n" + "=" * 60)
    print("RAG RETRIEVAL TEST")
    print("=" * 60)

    test_queries = [
        "How many days do I have to return an apparel product?",
        "What happens if my order is delayed?",
        "How does a COD refund work?"
    ]

    for query in test_queries:

        print("\n" + "-" * 60)
        print("QUERY:")
        print(query)

        results = retrieve_policy(
            query,
            top_k=3
        )

        print("\nTOP RESULTS:")

        for rank, result in enumerate(
            results,
            start=1
        ):

            print(
                f"\n{rank}. "
                f"{result['title']} "
                f"({result['document_id']})"
            )

            print(
                f"Score: {result['score']}"
            )

            print(
                f"Text: {result['text']}"
            )