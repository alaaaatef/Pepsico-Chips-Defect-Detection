import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

from dataset import ChipsDataset
from transforms import get_val_test_transforms
from model import build_model


# =====================================
# Configuration
# =====================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BATCH_SIZE = 32


# =====================================
# Load Test Dataset
# =====================================

test_dataset = ChipsDataset(
    root_dir="data/Test",
    transform=get_val_test_transforms(),
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
)


# =====================================
# Load Model
# =====================================

model = build_model(num_classes=2)

model.load_state_dict(torch.load("best_model.pth", map_location=DEVICE))

model.to(DEVICE)

model.eval()


# =====================================
# Evaluation
# =====================================

all_predictions = []
all_labels = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(DEVICE)

        outputs = model(images)

        predictions = torch.argmax(outputs, dim=1)

        all_predictions.extend(predictions.cpu().numpy())
        all_labels.extend(labels.numpy())


# =====================================
# Metrics
# =====================================

accuracy = accuracy_score(all_labels, all_predictions)

precision = precision_score(all_labels, all_predictions)

recall = recall_score(all_labels, all_predictions)

f1 = f1_score(all_labels, all_predictions)

cm = confusion_matrix(all_labels, all_predictions)

print("=" * 50)

print(f"Test Accuracy : {accuracy:.4f}")

print(f"Precision     : {precision:.4f}")

print(f"Recall        : {recall:.4f}")

print(f"F1 Score      : {f1:.4f}")

print("=" * 50)

print("\nConfusion Matrix")

print(cm)

print("\nClassification Report")

print(classification_report(
    all_labels,
    all_predictions,
    target_names=["Defective", "Non-Defective"]
))