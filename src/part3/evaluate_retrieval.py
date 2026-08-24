# ============================================================
# PART 3 — RAG RETRIEVAL EVALUATION
# Precision@3 and Recall@3
# Document-level scoring with deduplication
# ============================================================

import sys
import os

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

sys.path.insert(0, PROJECT_ROOT)

from src.part3.rag import retrieve_policy
from src.part3.kb.policy_documents import RETRIEVAL_EVALUATION


TOP_K = 3


def deduplicate_documents(results):
    """
    Convert retrieved chunks into ranked unique parent documents.

    Example:
        POL005, POL006, POL006
    becomes:
        POL005, POL006
    """

    unique_documents = []

    for result in results:
        document_id = result["document_id"]

        if document_id not in unique_documents:
            unique_documents.append(document_id)

        if len(unique_documents) == TOP_K:
            break

    return unique_documents


def evaluate_query(query_data):

    query = query_data["query"]

    relevant_documents = set(
        query_data["relevant_documents"]
    )

    # Retrieve chunks
    results = retrieve_policy(
        query,
        top_k=TOP_K
    )

    # Original chunk-level results
    retrieved_chunks = [
        result["document_id"]
        for result in results
    ]

    # IMPORTANT:
    # Map chunks to parent documents and deduplicate
    retrieved_documents = deduplicate_documents(results)

    # Relevant retrieved documents
    relevant_retrieved = (
        set(retrieved_documents)
        & relevant_documents
    )

    # Document-level Precision@3
    precision = (
        len(relevant_retrieved)
        / TOP_K
    )

    # Document-level Recall@3
    recall = (
        len(relevant_retrieved)
        / len(relevant_documents)
    )

    return {
        "query": query,
        "retrieved_chunks": retrieved_chunks,
        "retrieved_documents": retrieved_documents,
        "relevant_documents": sorted(
            relevant_documents
        ),
        "relevant_retrieved": sorted(
            relevant_retrieved
        ),
        "precision_at_3": precision,
        "recall_at_3": recall
    }


def main():

    print("=" * 70)
    print("PART 3 — RAG RETRIEVAL EVALUATION")
    print("DOCUMENT-LEVEL PRECISION@3 / RECALL@3")
    print("=" * 70)

    total_precision = 0.0
    total_recall = 0.0

    for number, query_data in enumerate(
        RETRIEVAL_EVALUATION,
        start=1
    ):

        result = evaluate_query(query_data)

        total_precision += result[
            "precision_at_3"
        ]

        total_recall += result[
            "recall_at_3"
        ]

        print("\n" + "-" * 70)
        print(f"Query {number}:")
        print(result["query"])

        print(
            "\nRelevant documents:",
            result["relevant_documents"]
        )

        print(
            "Retrieved chunks:",
            result["retrieved_chunks"]
        )

        print(
            "Top-3 unique documents:",
            result["retrieved_documents"]
        )

        print(
            "Relevant retrieved:",
            result["relevant_retrieved"]
        )

        print("\nArithmetic:")

        print(
            f"Precision@3 = "
            f"{len(result['relevant_retrieved'])} "
            f"/ {TOP_K} "
            f"= {result['precision_at_3']:.3f}"
        )

        print(
            f"Recall@3 = "
            f"{len(result['relevant_retrieved'])} "
            f"/ {len(result['relevant_documents'])} "
            f"= {result['recall_at_3']:.3f}"
        )

    number_of_queries = len(
        RETRIEVAL_EVALUATION
    )

    average_precision = (
        total_precision
        / number_of_queries
    )

    average_recall = (
        total_recall
        / number_of_queries
    )

    print("\n" + "=" * 70)
    print("FINAL RETRIEVAL RESULTS")
    print("=" * 70)

    print(
        f"Average Precision@3: "
        f"{average_precision:.3f}"
    )

    print(
        f"Average Recall@3: "
        f"{average_recall:.3f}"
    )

    print("=" * 70)


if __name__ == "__main__":
    main()