import os
import random
import numpy as np
import torch
import torchvision
from torchvision import datasets, transforms, models
from torch import nn, optim
from torch.utils.data import DataLoader, Subset, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)
from PIL import Image

# ============================================================
# PART 2 — PRODUCT IMAGE CATEGORISER
# Fashion-MNIST + ResNet-18 Transfer Learning
# ============================================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 65)
print("PART 2 — PRODUCT IMAGE CATEGORISER")
print("=" * 65)
print(f"Device: {device}")
print(f"PyTorch: {torch.__version__}")
print(f"Torchvision: {torchvision.__version__}")

# ------------------------------------------------------------
# Paths
# ------------------------------------------------------------

DATA_ROOT = "./data"
MODEL_DIR = "./models"
SAMPLE_DIR = "./data/sample_images"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(SAMPLE_DIR, exist_ok=True)

MODEL_PATH = os.path.join(MODEL_DIR, "product_classifier.pt")

# ------------------------------------------------------------
# Class names
# ------------------------------------------------------------

class_names = [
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

NUM_CLASSES = 10

# ------------------------------------------------------------
# Image transforms
# ------------------------------------------------------------
# Fashion-MNIST is grayscale.
# ResNet-18 expects 3-channel 224x224 images.
# ImageNet normalization is required for pretrained weights.
# ------------------------------------------------------------

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# ------------------------------------------------------------
# Load Fashion-MNIST
# ------------------------------------------------------------

print("\nLoading Fashion-MNIST...")

full_train_dataset = datasets.FashionMNIST(
    root=DATA_ROOT,
    train=True,
    download=True,
    transform=transform
)

test_dataset = datasets.FashionMNIST(
    root=DATA_ROOT,
    train=False,
    download=True,
    transform=transform
)

print(f"Full training set: {len(full_train_dataset)}")
print(f"Test set: {len(test_dataset)}")

# ------------------------------------------------------------
# Stratified train/validation split
# 54,000 train + 6,000 validation
# Test remains completely untouched.
# ------------------------------------------------------------

targets = np.array(full_train_dataset.targets)

train_indices, val_indices = train_test_split(
    np.arange(len(full_train_dataset)),
    test_size=6000,
    random_state=SEED,
    stratify=targets
)

train_subset = Subset(full_train_dataset, train_indices)
val_subset = Subset(full_train_dataset, val_indices)

print("\nDataset split:")
print(f"Train:      {len(train_subset)}")
print(f"Validation: {len(val_subset)}")
print(f"Test:       {len(test_dataset)}")

# ------------------------------------------------------------
# DataLoaders
# ------------------------------------------------------------

BATCH_SIZE = 64

train_loader = DataLoader(
    train_subset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

val_loader = DataLoader(
    val_subset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

# ------------------------------------------------------------
# Load pretrained ResNet-18
# ------------------------------------------------------------

print("\nLoading pretrained ResNet-18...")

weights = models.ResNet18_Weights.DEFAULT
resnet = models.resnet18(weights=weights)

# ------------------------------------------------------------
# Freeze entire pretrained backbone
# ------------------------------------------------------------

for param in resnet.parameters():
    param.requires_grad = False

feature_dim = resnet.fc.in_features

# Remove classifier.
# We only need the 512-dimensional backbone representation.
resnet.fc = nn.Identity()

resnet = resnet.to(device)
resnet.eval()

print(f"Backbone feature dimension: {feature_dim}")
print("Backbone frozen: YES")

# ------------------------------------------------------------
# Feature extraction / caching
# ------------------------------------------------------------
# This is the important CPU-speed optimisation.
# The frozen ResNet is run ONCE over each split.
# The resulting features are then stored in RAM.
# ------------------------------------------------------------

# ------------------------------------------------------------
# Feature extraction / disk caching
# ------------------------------------------------------------

CACHE_DIR = "./data/cached_features"
os.makedirs(CACHE_DIR, exist_ok=True)


def extract_features(model, loader, split_name, cache_file):

    # If the features were already extracted, load them
    # instead of running ResNet again.
    if os.path.exists(cache_file):

        print(
            f"\nFound cached {split_name} features."
        )

        cached = torch.load(
            cache_file,
            map_location="cpu"
        )

        features = cached["features"]
        labels = cached["labels"]

        print(
            f"Loaded {split_name}: "
            f"{features.shape}"
        )

        return features, labels

    features = []
    labels = []

    print(
        f"\nExtracting {split_name} features..."
    )

    with torch.no_grad():

        for batch_number, (images, batch_labels) in enumerate(loader):

            images = images.to(device)

            batch_features = model(images)

            features.append(
                batch_features.cpu()
            )

            labels.append(
                batch_labels.cpu()
            )

            if (batch_number + 1) % 25 == 0:

                print(
                    f"{split_name}: "
                    f"{batch_number + 1}/{len(loader)} batches"
                )

    features = torch.cat(features)
    labels = torch.cat(labels)

    # Save features to disk.
    torch.save(
        {
            "features": features,
            "labels": labels
        },
        cache_file
    )

    print(
        f"\n{split_name} features cached: "
        f"{features.shape}"
    )

    print(
        f"Saved to: {cache_file}"
    )

    return features, labels

train_features, train_labels = extract_features(
    resnet,
    train_loader,
    "TRAIN",
    "./data/cached_features/train_features.pt"
)

val_features, val_labels = extract_features(
    resnet,
    val_loader,
    "VALIDATION",
    "./data/cached_features/val_features.pt"
)

test_features, test_labels = extract_features(
    resnet,
    test_loader,
    "TEST",
    "./data/cached_features/test_features.pt"
)



val_features, val_labels = extract_features(
    resnet,
    val_loader,
    "VALIDATION",
    "./data/cached_features/val_features.pt"
)

test_features, test_labels = extract_features(
    resnet,
    test_loader,
    "TEST",
    "./data/cached_features/test_features.pt"
)
# ------------------------------------------------------------
# Classifier head
# ------------------------------------------------------------

classifier = nn.Linear(
    feature_dim,
    NUM_CLASSES
).to(device)

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    classifier.parameters(),
    lr=0.001
)

# ------------------------------------------------------------
# Train classifier head on cached features
# ------------------------------------------------------------

HEAD_EPOCHS = 10

cached_train_dataset = TensorDataset(
    train_features,
    train_labels
)

cached_val_dataset = TensorDataset(
    val_features,
    val_labels
)

cached_train_loader = DataLoader(
    cached_train_dataset,
    batch_size=256,
    shuffle=True
)

cached_val_loader = DataLoader(
    cached_val_dataset,
    batch_size=256,
    shuffle=False
)


def evaluate_head():
    classifier.eval()

    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for features, labels in cached_val_loader:

            features = features.to(device)

            outputs = classifier(features)

            predictions = torch.argmax(outputs, dim=1)

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_labels.extend(
                labels.numpy()
            )

    return accuracy_score(
        all_labels,
        all_predictions
    )


print("\n" + "=" * 65)
print("TRAINING CLASSIFIER HEAD ON CACHED FEATURES")
print("=" * 65)

best_val_accuracy = 0.0

for epoch in range(HEAD_EPOCHS):

    classifier.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for features, labels in cached_train_loader:

        features = features.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = classifier(features)

        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        predictions = torch.argmax(outputs, dim=1)

        correct += (
            predictions == labels
        ).sum().item()

        total += labels.size(0)

    train_accuracy = 100 * correct / total

    val_accuracy = evaluate_head()

    best_val_accuracy = max(
        best_val_accuracy,
        val_accuracy
    )

    print(
        f"Epoch [{epoch + 1}/{HEAD_EPOCHS}] "
        f"Loss: {running_loss / len(cached_train_loader):.4f} "
        f"Train Acc: {train_accuracy:.2f}% "
        f"Val Acc: {val_accuracy * 100:.2f}%"
    )

print(
    f"\nBest feature-extraction validation accuracy: "
    f"{best_val_accuracy * 100:.2f}%"
)

# ------------------------------------------------------------
# Fine-tuning decision
# ------------------------------------------------------------
# Assignment requirement:
# If validation accuracy < 80%, unfreeze late layers
# and fine-tune at a lower learning rate.
#
# We only perform this if the actual validation result
# requires it.
# ------------------------------------------------------------

if best_val_accuracy < 0.80:

    print("\n" + "=" * 65)
    print("VALIDATION ACCURACY < 80%")
    print("STARTING GRADUAL FINE-TUNING")
    print("=" * 65)

    # Recreate ResNet-18 because the previous model has
    # Identity as its classifier.
    resnet_ft = models.resnet18(weights=weights)

    # Freeze everything first.
    for param in resnet_ft.parameters():
        param.requires_grad = False

    # Unfreeze late layer: layer4
    for param in resnet_ft.layer4.parameters():
        param.requires_grad = True

    # New 10-class classifier
    resnet_ft.fc = nn.Linear(
        resnet_ft.fc.in_features,
        NUM_CLASSES
    )

    # Classifier must train.
    for param in resnet_ft.fc.parameters():
        param.requires_grad = True

    resnet_ft = resnet_ft.to(device)

    ft_criterion = nn.CrossEntropyLoss()

    ft_optimizer = optim.Adam(
        filter(
            lambda p: p.requires_grad,
            resnet_ft.parameters()
        ),
        lr=0.0001
    )

    FT_EPOCHS = 3

    print(
        "\nFine-tuning only layer4 + classifier"
    )
    print(
        f"Learning rate: 0.0001"
    )
    print(
        f"Epochs: {FT_EPOCHS}"
    )

    for epoch in range(FT_EPOCHS):

        resnet_ft.train()

        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in DataLoader(
            train_subset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=0
        ):

            images = images.to(device)
            labels = labels.to(device)

            ft_optimizer.zero_grad()

            outputs = resnet_ft(images)

            loss = ft_criterion(
                outputs,
                labels
            )

            loss.backward()
            ft_optimizer.step()

            running_loss += loss.item()

            predictions = torch.argmax(
                outputs,
                dim=1
            )

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

        # Validation
        resnet_ft.eval()

        val_correct = 0
        val_total = 0

        with torch.no_grad():

            for images, labels in DataLoader(
                val_subset,
                batch_size=BATCH_SIZE,
                shuffle=False,
                num_workers=0
            ):

                images = images.to(device)
                labels = labels.to(device)

                outputs = resnet_ft(images)

                predictions = torch.argmax(
                    outputs,
                    dim=1
                )

                val_correct += (
                    predictions == labels
                ).sum().item()

                val_total += labels.size(0)

        val_accuracy = val_correct / val_total

        print(
            f"Fine-tune Epoch [{epoch + 1}/{FT_EPOCHS}] "
            f"Loss: {running_loss / len(train_loader):.4f} "
            f"Train Acc: {100 * correct / total:.2f}% "
            f"Val Acc: {100 * val_accuracy:.2f}%"
        )

    final_model = resnet_ft

else:

    print("\n" + "=" * 65)
    print("FEATURE EXTRACTION WAS SUFFICIENT")
    print("=" * 65)

    # Build the final model using the frozen backbone
    # + trained classifier head.
    final_model = models.resnet18(weights=weights)

    for param in final_model.parameters():
        param.requires_grad = False

    final_model.fc = classifier

    final_model = final_model.to(device)

# ------------------------------------------------------------
# Final test evaluation
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("FINAL TEST EVALUATION")
print("=" * 65)

final_model.eval()

all_test_predictions = []
all_test_labels = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)

        outputs = final_model(images)

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        all_test_predictions.extend(
            predictions.cpu().numpy()
        )

        all_test_labels.extend(
            labels.numpy()
        )

test_accuracy = accuracy_score(
    all_test_labels,
    all_test_predictions
)

print(
    f"\nFINAL TEST ACCURACY: "
    f"{test_accuracy * 100:.2f}%"
)

# ------------------------------------------------------------
# Confusion matrix
# ------------------------------------------------------------

cm = confusion_matrix(
    all_test_labels,
    all_test_predictions,
    labels=list(range(NUM_CLASSES))
)

print("\n" + "=" * 65)
print("10 x 10 CONFUSION MATRIX")
print("=" * 65)

print("Rows = True class")
print("Columns = Predicted class\n")

print(cm)

# ------------------------------------------------------------
# Per-class precision / recall
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("PER-CLASS PRECISION / RECALL")
print("=" * 65)

report = classification_report(
    all_test_labels,
    all_test_predictions,
    target_names=class_names,
    digits=4
)

print(report)

# ------------------------------------------------------------
# Find strongest confusion pairs
# ------------------------------------------------------------

cm_pairs = []

for i in range(NUM_CLASSES):
    for j in range(NUM_CLASSES):

        if i != j:
            cm_pairs.append(
                (
                    cm[i, j],
                    class_names[i],
                    class_names[j]
                )
            )

cm_pairs.sort(
    reverse=True,
    key=lambda x: x[0]
)

print("\n" + "=" * 65)
print("TOP CONFUSION PAIRS")
print("=" * 65)

for count, true_class, predicted_class in cm_pairs[:5]:

    print(
        f"True '{true_class}' → "
        f"Predicted '{predicted_class}': "
        f"{count}"
    )

# ------------------------------------------------------------
# Export 5 REAL test images
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("EXPORTING REAL TEST IMAGES")
print("=" * 65)

# Use fixed test indices covering different classes.
selected_indices = [
    0,
    1,
    2,
    3,
    4
]

for export_number, index in enumerate(
    selected_indices,
    start=1
):

    image, label = test_dataset[index]

    # Convert normalized tensor back to grayscale.
    # Fashion-MNIST source image is available through
    # the dataset without transformation.
    raw_dataset = datasets.FashionMNIST(
        root=DATA_ROOT,
        train=False,
        download=False,
        transform=None
    )

    raw_image, raw_label = raw_dataset[index]

    filename = (
        f"{export_number:02d}_"
        f"{class_names[raw_label].lower().replace('/', '_').replace(' ', '_')}.png"
    )

    filepath = os.path.join(
        SAMPLE_DIR,
        filename
    )

    raw_image.save(filepath)

    print(
        f"Saved: {filepath} "
        f"(true label: {class_names[raw_label]})"
    )

# ------------------------------------------------------------
# Save model
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("SAVING MODEL")
print("=" * 65)

torch.save(
    {
        "model_state_dict": final_model.state_dict(),
        "class_names": class_names,
        "num_classes": NUM_CLASSES,
        "architecture": "resnet18",
        "input_size": 224,
        "imagenet_mean": [
            0.485,
            0.456,
            0.406
        ],
        "imagenet_std": [
            0.229,
            0.224,
            0.225
        ]
    },
    MODEL_PATH
)

print(f"Saved model: {MODEL_PATH}")

# ------------------------------------------------------------
# Final summary
# ------------------------------------------------------------

print("\n" + "=" * 65)
print("PART 2 COMPLETED")
print("=" * 65)

print(f"Train images:      {len(train_subset)}")
print(f"Validation images: {len(val_subset)}")
print(f"Test images:       {len(test_dataset)}")
print(
    f"Feature extraction validation accuracy: "
    f"{best_val_accuracy * 100:.2f}%"
)
print(
    f"Final test accuracy: "
    f"{test_accuracy * 100:.2f}%"
)
print(f"Model: {MODEL_PATH}")
print(f"Sample images: {SAMPLE_DIR}")