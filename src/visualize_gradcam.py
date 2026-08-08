import cv2
import matplotlib.pyplot as plt


# =====================================
# Configuration
# =====================================

IMAGE_PATH = "gradcam_output.png"


# =====================================
# Load Grad-CAM Result
# =====================================

image = cv2.imread(IMAGE_PATH)

if image is None:
    raise FileNotFoundError(
        f"Grad-CAM output not found:\n{IMAGE_PATH}"
    )


# Convert BGR to RGB
image = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2RGB
)


# =====================================
# Display Grad-CAM
# =====================================

plt.figure(
    figsize=(8, 8)
)

plt.imshow(image)

plt.title(
    "Grad-CAM - Model Attention",
    fontsize=16
)

plt.axis("off")

plt.tight_layout()

plt.show()