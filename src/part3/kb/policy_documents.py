# ============================================================
# PART 3 — FLIPKART SUPPORT AGENT
# Policy Knowledge Base
# ============================================================

POLICY_DOCUMENTS = [
    {
        "id": "POL001",
        "title": "Apparel Return Window",
        "text": (
            "Apparel products can be returned within 7 days of delivery. "
            "The product should be unused and in its original condition. "
            "Tags, packaging and included accessories should be retained where applicable."
        ),
    },
    {
        "id": "POL002",
        "title": "Footwear Return Window",
        "text": (
            "Footwear products can be returned within 7 days of delivery. "
            "The footwear should be unused and returned in its original condition. "
            "Original packaging should be retained where applicable."
        ),
    },
    {
        "id": "POL003",
        "title": "Electronics Return Window",
        "text": (
            "Eligible electronics products may be returned within 7 days of delivery. "
            "Some electronics may require troubleshooting before a return is approved. "
            "The product and included accessories should be available for inspection."
        ),
    },
    {
        "id": "POL004",
        "title": "Home Products Return Window",
        "text": (
            "Eligible home products can generally be returned within 7 days of delivery. "
            "The product should be unused and in its original condition. "
            "Certain large or installation-based products may have different eligibility conditions."
        ),
    },
    {
        "id": "POL005",
        "title": "COD Refund Timeline",
        "text": (
            "For a successfully processed COD return, the refund is initiated after the returned product passes the required checks. "
            "The refund timeline depends on the selected refund method and banking partner. "
            "Customers should allow additional processing time after the refund is initiated."
        ),
    },
    {
        "id": "POL006",
        "title": "Prepaid Refund Timeline",
        "text": (
            "For prepaid orders, an approved refund is generally sent back through the original payment method. "
            "The exact credit time depends on the payment provider or bank. "
            "Customers should check their payment account if the refund has been marked as completed."
        ),
    },
    {
        "id": "POL007",
        "title": "Delivery SLA",
        "text": (
            "The estimated delivery date shown at checkout is the primary delivery estimate for an order. "
            "Delivery time can vary based on seller processing, destination and logistics conditions. "
            "Customers can track the latest shipment status from the order details."
        ),
    },
    {
        "id": "POL008",
        "title": "Delayed Delivery",
        "text": (
            "If an order passes its estimated delivery date, the customer should first check the latest tracking status. "
            "Logistics delays can occur because of weather, operational disruptions or destination constraints. "
            "Support can review the shipment status when the order remains delayed."
        ),
    },
    {
        "id": "POL009",
        "title": "Reverse Pickup Eligibility",
        "text": (
            "Reverse pickup is available for eligible return requests in supported locations. "
            "Pickup availability depends on the product, seller, destination and logistics coverage. "
            "The pickup option is shown during the return request process when available."
        ),
    },
    {
        "id": "POL010",
        "title": "Return Condition Requirements",
        "text": (
            "Returned products should normally be unused and in acceptable original condition. "
            "Original packaging, accessories, manuals and tags should be retained where applicable. "
            "Products that do not satisfy applicable return conditions may require additional review."
        ),
    },
    {
        "id": "POL011",
        "title": "Damaged Product",
        "text": (
            "Customers should report a product that arrives damaged through the order support or return workflow. "
            "The request may require photographs or other information to support verification. "
            "The resolution depends on the product category and the applicable return policy."
        ),
    },
    {
        "id": "POL012",
        "title": "Wrong Product Received",
        "text": (
            "If the delivered product is different from the product ordered, the customer should raise a return or replacement request promptly. "
            "The product and its packaging may need to be available for verification. "
            "The available resolution depends on eligibility and inventory."
        ),
    },
    {
        "id": "POL013",
        "title": "Replacement Eligibility",
        "text": (
            "Replacement is available only for products and orders that support replacement. "
            "Availability can depend on product condition, seller policy and replacement stock. "
            "If replacement is unavailable, an eligible return or refund option may be offered."
        ),
    },
    {
        "id": "POL014",
        "title": "Order Tracking",
        "text": (
            "Customers can view the latest shipment status from the order details page. "
            "Tracking information is updated as the shipment moves through the delivery network. "
            "The displayed estimated delivery date may change when logistics conditions change."
        ),
    },
]


# ------------------------------------------------------------
# Retrieval evaluation answer key
# Each query maps to parent DOCUMENT IDs, not chunks.
# ------------------------------------------------------------

RETRIEVAL_EVALUATION = [
    {
        "query": "How many days do I have to return an apparel product?",
        "relevant_documents": ["POL001"],
    },
    {
        "query": "How long can I return an electronics product?",
        "relevant_documents": ["POL003"],
    },
    {
        "query": "How does a COD refund work?",
        "relevant_documents": ["POL005"],
    },
    {
        "query": "Can my return be picked up from my address?",
        "relevant_documents": ["POL009"],
    },
    {
        "query": "What should I do if my order is delayed?",
        "relevant_documents": ["POL008", "POL014"],
    },
    {
        "query": "What happens if I receive the wrong product?",
        "relevant_documents": ["POL012"],
    },
    {
        "query": "What condition should a returned product be in?",
        "relevant_documents": ["POL010"],
    },
]


if __name__ == "__main__":
    print("=" * 60)
    print("FLIPKART POLICY KNOWLEDGE BASE")
    print("=" * 60)

    print(f"Policy documents: {len(POLICY_DOCUMENTS)}")
    print(f"Evaluation queries: {len(RETRIEVAL_EVALUATION)}")

    for doc in POLICY_DOCUMENTS:
        print(f"{doc['id']}: {doc['title']}")

    print("\nKnowledge base loaded successfully.")