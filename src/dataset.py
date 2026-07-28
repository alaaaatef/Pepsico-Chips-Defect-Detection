from pathlib import Path
import cv2
from torch.utils.data import Dataset

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


class ChipsDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = Path(root_dir)
        self.transform = transform

        self.class_names = ["Defective", "Non-Defective"]

        self.class_to_idx = {
            "Defective": 0,
            "Non-Defective": 1
}

        self.samples = []

        for class_name in self.class_names:

            class_folder = self.root_dir / class_name

            for img_path in class_folder.iterdir():

                if img_path.is_file() and img_path.suffix.lower() in VALID_EXTENSIONS:
                    self.samples.append({
                        "path": str(img_path),
                        "label": self.class_to_idx[class_name]
})

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        sample = self.samples[index]

        image_path = sample["path"]
        label = sample["label"]

        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if self.transform:
            image = self.transform(image=image)["image"]

        return image, label