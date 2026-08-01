import os
import torch
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
)

from dataset import ChipsDataset
from transforms import get_val_test_transforms
from model import build_model


# =====================================
# Configuration
# =====================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 32

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

print("=" * 50)
print("Saving files to:")
print(ROOT_DIR)
print("=" * 50)


# =====================================
# Load Test Dataset
# =====================================

test_dataset = ChipsDataset(
    root_dir=os.path.join(ROOT_DIR, "data", "Test"),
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

model.load_state_dict(
    torch.load(
        os.path.join(ROOT_DIR, "best_model.pth"),
        map_location=DEVICE,
    )
)

model.to(DEVICE)
model.eval()


# =====================================
# Prediction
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
# Defective = class 0
# =====================================

accuracy = accuracy_score(
    all_labels,
    all_predictions,
)

precision = precision_score(
    all_labels,
    all_predictions,
    pos_label=0,
)

recall = recall_score(
    all_labels,
    all_predictions,
    pos_label=0,
)

f1 = f1_score(
    all_labels,
    all_predictions,
    pos_label=0,
)

cm = confusion_matrix(
    all_labels,
    all_predictions,
)

report = classification_report(
    all_labels,
    all_predictions,
    labels=[0, 1],
    target_names=[
        "Defective",
        "Non-Defective",
    ],
)


# =====================================
# Print Results
# =====================================

print("=" * 50)
print("Evaluation Results (Defective Class)")
print("=" * 50)

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")

print("=" * 50)

print("\nConfusion Matrix")
print(cm)

print("\nClassification Report")
print(report)


# =====================================
# Save Confusion Matrix
# =====================================

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=[
        "Defective",
        "Non-Defective",
    ],
)

disp.plot(cmap="Blues")

plt.title("Confusion Matrix - Chips Defect Detection")

cm_path = os.path.join(ROOT_DIR, "confusion_matrix.png")

plt.savefig(
    cm_path,
    dpi=300,
    bbox_inches="tight",
)

plt.close()

print("Saved:", cm_path)


# =====================================
# Save Results
# =====================================

results_path = os.path.join(ROOT_DIR, "results.txt")

with open(results_path, "w") as file:

    file.write("Evaluation Results (Defective Class)\n")
    file.write("=" * 50 + "\n")

    file.write(f"Accuracy  : {accuracy:.4f}\n")
    file.write(f"Precision : {precision:.4f}\n")
    file.write(f"Recall    : {recall:.4f}\n")
    file.write(f"F1 Score  : {f1:.4f}\n")

print("Saved:", results_path)


report_path = os.path.join(ROOT_DIR, "classification_report.txt")

with open(report_path, "w") as file:
    file.write(report)

print("Saved:", report_path)


matrix_path = os.path.join(ROOT_DIR, "confusion_matrix.txt")

with open(matrix_path, "w") as file:
    file.write(str(cm))

print("Saved:", matrix_path)


print("=" * 50)
print("Evaluation completed successfully")
print("=" * 50)