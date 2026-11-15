"""Load strike labels with the same image preprocessing as VietNameOCR."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class StrikeDataset(Dataset):
    """Return (RGB tensor, label); 0 = Gach_Ten and 1 = Ten."""

    def __init__(self, root, annotation_file, image_height=32, image_width=256):
        self.root = Path(root)
        self.image_height = int(image_height)
        self.image_width = int(image_width)
        if self.image_height <= 0 or self.image_width <= 0:
            raise ValueError("Image height and width must be positive.")

        self.samples = []
        annotation_path = self.root / annotation_file
        with annotation_path.open("r", encoding="utf-8-sig") as annotation:
            for line_no, raw in enumerate(annotation, start=1):
                line = raw.strip()
                if not line:
                    continue
                parts = line.split(maxsplit=1)
                if len(parts) != 2:
                    raise ValueError(f"Invalid annotation at {annotation_path}:{line_no}: {line!r}")
                relative_path, label_text = parts
                label = int(label_text)
                if label not in (0, 1):
                    raise ValueError(f"Invalid label at {annotation_path}:{line_no}: {label}")
                self.samples.append((self.root / relative_path, label))

        if not self.samples:
            raise ValueError(f"No samples found in {annotation_path}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, label = self.samples[index]
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            width, height = image.size
            new_width = max(1, min(int(self.image_height * width / height), self.image_width))
            image = image.resize((new_width, self.image_height), Image.Resampling.LANCZOS)
            array = np.asarray(image, dtype=np.float32) / 255.0

        image_tensor = torch.from_numpy(array).permute(2, 0, 1)
        # Black padding on the right, matching VietNameOCR.preprocess_image.
        padded = torch.zeros((3, self.image_height, self.image_width), dtype=torch.float32)
        padded[:, :, :new_width] = image_tensor
        return padded, torch.tensor(label, dtype=torch.long)
