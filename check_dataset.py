from pathlib import Path

train_path = Path("data/Train")

for cls in ["Defective", "Non-Defective"]:

    count = 0

    for img in (train_path / cls).iterdir():

        if img.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"]:
            count += 1

    print(cls, count)