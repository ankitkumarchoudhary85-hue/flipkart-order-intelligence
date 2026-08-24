# ============================================================
# PART 3 — GROUNDEDNESS CHECKER
# ============================================================

import re


def _normalize(text: str) -> set:
    """
    Convert text into a set of meaningful words.
    """

    text = text.lower()

    words = re.findall(
        r"[a-zA-Z0-9]+",
        text
    )

    stop_words = {
        "the", "a", "an", "and", "or",
        "is", "are", "was", "were",
        "to", "of", "in", "on", "for",
        "with", "can", "be", "within",
        "from", "after", "if", "my",
        "your", "do", "i", "have"
    }

    return {
        word
        for word in words
        if word not in stop_words
    }


def check_groundedness(
    response: str,
    evidence: list,
    minimum_overlap: float = 0.20
) -> dict:
    """
    Check whether the response is supported by
    the retrieved policy evidence.
    """

    if not response or not evidence:
        return {
            "grounded": False,
            "overlap_score": 0.0,
            "evidence_used": []
        }

    response_words = _normalize(response)

    best_overlap = 0.0
    supporting_documents = []

    for item in evidence:

        evidence_text = item.get(
            "text",
            ""
        )

        evidence_words = _normalize(
            evidence_text
        )

        if not response_words or not evidence_words:
            continue

        # ----------------------------------------------------
        # Numeric consistency
        # ----------------------------------------------------

        response_numbers = set(
            re.findall(
                r"\b\d+(?:\.\d+)?\b",
                response
            )
        )

        evidence_numbers = set(
            re.findall(
                r"\b\d+(?:\.\d+)?\b",
                evidence_text
            )
        )

        # If response contains numbers that are not
        # supported by the evidence, reject it.
        if not response_numbers.issubset(
            evidence_numbers
        ):
            continue

        # ----------------------------------------------------
        # Word overlap
        # ----------------------------------------------------

        common_words = (
            response_words
            & evidence_words
        )

        overlap = (
            len(common_words)
            /
            max(
                1,
                len(response_words)
            )
        )

        if overlap > best_overlap:
            best_overlap = overlap

        if overlap >= minimum_overlap:

            supporting_documents.append(
                item.get(
                    "document_id",
                    "UNKNOWN"
                )
            )

    grounded = (
        best_overlap >= minimum_overlap
        and len(supporting_documents) > 0
    )

    return {
        "grounded": grounded,
        "overlap_score": round(
            best_overlap,
            4
        ),
        "evidence_used": list(
            dict.fromkeys(
                supporting_documents
            )
        )
    }


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    print("=" * 60)
    print("GROUNDEDNESS CHECKER TEST")
    print("=" * 60)

    evidence = [
        {
            "document_id": "POL001",
            "text":
            "Apparel products can be returned "
            "within 7 days of delivery."
        }
    ]

    grounded_response = (
        "Apparel products can be returned "
        "within 7 days of delivery."
    )

    ungrounded_response = (
        "Apparel products can be returned "
        "within 30 days of delivery."
    )

    print("\nTest 1 — Grounded response")

    result = check_groundedness(
        grounded_response,
        evidence
    )

    print(result)


    print("\nTest 2 — Unsupported response")

    result = check_groundedness(
        ungrounded_response,
        evidence
    )

    print(result)


    print("\n" + "=" * 60)
    print("GROUNDEDNESS TEST COMPLETED")
    print("=" * 60)