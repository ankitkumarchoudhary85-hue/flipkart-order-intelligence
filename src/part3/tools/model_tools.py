# ============================================================
# PART 3 — REAL MODEL TOOLS
# ============================================================

import os
import joblib
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms, models
from torch import nn


# ------------------------------------------------------------
# Project paths
# ------------------------------------------------------------

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../../..")
)

RETURN_MODEL_PATH = os.path.join(
    PROJECT_ROOT,
    "models",
    "return_risk_model.pkl"
)

IMAGE_MODEL_PATH = os.path.join(
    PROJECT_ROOT,
    "models",
    "product_classifier.pt"
)


# ------------------------------------------------------------
# Part 1 — Return Risk Tool
# ------------------------------------------------------------

# This value will be replaced with the actual t*_rf value
# calculated from your Random Forest in Part 1.


def check_return_risk(order_features: dict) -> dict:
    """
    Load the real Part 1 Random Forest pipeline and
    predict return probability.
    """

    if not os.path.exists(RETURN_MODEL_PATH):
        raise FileNotFoundError(
            f"Return-risk model not found: {RETURN_MODEL_PATH}"
        )

    artifact = joblib.load(RETURN_MODEL_PATH)

    model = artifact["model"]
    t_rf = float(artifact["t_rf"])

    order_df = pd.DataFrame([order_features])

    probability = float(
        model.predict_proba(order_df)[0][1]
    )

    # Risk buckets anchored to t*_rf.
    if probability < t_rf:
        bucket = "Low"
    elif probability >= t_rf + 0.15:
        bucket = "High"
    else:
        bucket = "Medium"

    return {
        "return_probability": round(probability, 4),
        "risk_bucket": bucket,
        "threshold_t_rf": t_rf
    }


# ------------------------------------------------------------
# Part 2 — Product Image Classifier
# ------------------------------------------------------------

CLASS_NAMES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot"
]


def load_image_classifier():

    if not os.path.exists(IMAGE_MODEL_PATH):
        raise FileNotFoundError(
            f"Image classifier not found: {IMAGE_MODEL_PATH}"
        )

    device = torch.device("cpu")

    # Same ResNet-18 architecture used in Part 2.
    model = models.resnet18(weights=None)

    model.fc = nn.Linear(
        model.fc.in_features,
        len(CLASS_NAMES)
    )

    checkpoint = torch.load(
        IMAGE_MODEL_PATH,
        map_location=device
    )

    # Your Part 2 checkpoint contains model_state_dict.
    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(device)
    model.eval()

    return model


IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def classify_product_image(image_path: str) -> dict:
    """
    Load the real Part 2 classifier and classify
    a real PNG image.
    """

    if not os.path.exists(image_path):
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    device = torch.device("cpu")

    model = load_image_classifier()

    image = Image.open(image_path).convert("L")

    image_tensor = IMAGE_TRANSFORM(image)
    image_tensor = image_tensor.unsqueeze(0)
    image_tensor = image_tensor.to(device)

    with torch.no_grad():

        outputs = model(image_tensor)

        probabilities = torch.softmax(outputs, dim=1)

        confidence, predicted = torch.max(
            probabilities,
            dim=1
        )

    label = CLASS_NAMES[predicted.item()]

    return {
        "predicted_category": label,
        "confidence": round(
            float(confidence.item()),
            4
        ),
        "image_path": image_path
    }


# ------------------------------------------------------------
# Basic direct test
# ------------------------------------------------------------

if __name__ == "__main__":

    print("=" * 60)
    print("PART 3 — MODEL TOOLS TEST")
    print("=" * 60)

    print("\nReturn model:")
    print(RETURN_MODEL_PATH)

    print("\nImage model:")
    print(IMAGE_MODEL_PATH)

    print("\nChecking model files...")

    print(
        "Return model exists:",
        os.path.exists(RETURN_MODEL_PATH)
    )

    print(
        "Image model exists:",
        os.path.exists(IMAGE_MODEL_PATH)
    )

    sample_dir = os.path.join(
        PROJECT_ROOT,
        "data",
        "sample_images"
    )

    if os.path.exists(sample_dir):

        images = [
            f for f in os.listdir(sample_dir)
            if f.lower().endswith(".png")
        ]

        if images:

            sample_image = os.path.join(
                sample_dir,
                images[0]
            )

            print("\nTesting image classifier:")
            print(sample_image)

            result = classify_product_image(
                sample_image
            )

            print("\nPrediction:")
            print(result)

    print("\nTool test completed.")