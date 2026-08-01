import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import (
    show_cam_on_image,
    preprocess_image,
)

from model import build_model


# =====================================
# Configuration
# =====================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

IMAGE_PATH = "data/Test/Defective/IMG_20210319_004811.jpg"

CLASS_NAMES = [
    "Defective",
    "Non-Defective"
]


# =====================================
# Load Model
# =====================================

model = build_model(
    num_classes=2
)

model.load_state_dict(
    torch.load(
        "best_model.pth",
        map_location=DEVICE
    )
)

model.to(DEVICE)
model.eval()


# =====================================
# Read Image
# =====================================

img = cv2.imread(IMAGE_PATH)

if img is None:
    raise FileNotFoundError(
        f"Image not found:\n{IMAGE_PATH}"
    )

img = cv2.cvtColor(
    img,
    cv2.COLOR_BGR2RGB
)

img = cv2.resize(
    img,
    (224, 224)
)

rgb_img = img.astype(np.float32) / 255.0


# =====================================
# Preprocess Image
# =====================================

input_tensor = preprocess_image(
    rgb_img,
    mean=[
        0.485,
        0.456,
        0.406
    ],
    std=[
        0.229,
        0.224,
        0.225
    ]
)

input_tensor = input_tensor.to(DEVICE)


# =====================================
# Prediction
# =====================================

with torch.no_grad():

    outputs = model(input_tensor)

    probabilities = torch.softmax(
        outputs,
        dim=1
    )

    confidence, prediction = torch.max(
        probabilities,
        dim=1
    )

predicted_class = CLASS_NAMES[
    prediction.item()
]

confidence_score = confidence.item() * 100

print("=" * 50)
print(f"Predicted Class : {predicted_class}")
print(f"Confidence      : {confidence_score:.2f}%")
print("=" * 50)


# =====================================
# Grad-CAM
# =====================================

target_layers = [
    model.features[8]
]

cam = GradCAM(
    model=model,
    target_layers=target_layers
)

grayscale_cam = cam(
    input_tensor=input_tensor
)[0]

visualization = show_cam_on_image(
    rgb_img,
    grayscale_cam,
    use_rgb=True
)


# =====================================
# Display Result
# =====================================

plt.figure(figsize=(6, 6))

plt.imshow(
    visualization
)

plt.title(
    f"{predicted_class}\nConfidence: {confidence_score:.2f}%"
)

plt.axis("off")

plt.savefig(
    "gradcam_output.png",
    dpi=400,
    bbox_inches="tight"
)

plt.show()


print("Grad-CAM saved successfully.")