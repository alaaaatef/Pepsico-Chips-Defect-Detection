from pathlib import Path
import torch

# ==========================
# Project Paths
# ==========================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"

TRAIN_DIR = DATA_DIR / "Train"
VAL_DIR = DATA_DIR / "Validation"
TEST_DIR = DATA_DIR / "Test"

# ==========================
# Training Settings
# ==========================

IMAGE_SIZE = 224

BATCH_SIZE = 32

NUM_CLASSES = 2

EPOCHS = 20

LEARNING_RATE = 1e-4

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CLASS_NAMES = [
    "Defective",
    "Non-Defective"
]