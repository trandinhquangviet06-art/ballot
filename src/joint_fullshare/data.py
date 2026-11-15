"""Dataset va preprocessing giong notebook: RGB, Lanczos, /255, black right pad."""
from pathlib import Path
import unicodedata
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader


def normalize_text(text):
    return " ".join(unicodedata.normalize("NFC", str(text)).strip().split())


def preprocess_image(image, image_height, image_width):
    image = image.convert("RGB")
    width, height = image.size
    new_width = max(1, min(int(image_height * width / height), image_width))
    image = image.resize((new_width, image_height), Image.Resampling.LANCZOS)
    array = np.asarray(image, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1)
    padded = torch.zeros((3, image_height, image_width), dtype=torch.float32)
    padded[:, :, :new_width] = tensor
    return padded


class JointDataset(Dataset):
    def __init__(self, annotation_root, image_root, split, task,
                 image_height, image_width, char_to_id):
        if task not in ("ocr", "strike"):
            raise ValueError(f"Task khong hop le: {task}")
        if image_height < 1 or image_width < 1:
            raise ValueError("Image dimensions phai > 0")
        self.task = task
        self.image_height = image_height
        self.image_width = image_width
        self.samples = []
        annotation_path = Path(annotation_root) / f"{split}_annotation.txt"
        with annotation_path.open(encoding="utf-8-sig") as handle:
            for line_no, raw in enumerate(handle, 1):
                line = raw.strip()
                if not line:
                    continue
                parts = line.split(maxsplit=1)
                if len(parts) != 2:
                    raise ValueError(f"Annotation loi: {annotation_path}:{line_no}")
                image_path, target = parts
                if task == "strike":
                    target = int(target)
                    if target not in (0, 1):
                        raise ValueError(f"Strike label khong hop le: {target}")
                else:
                    # Giu dung notebook: target da normalize ngay khi doc.
                    target = normalize_text(target)
                    unknown = set(target) - set(char_to_id)
                    if not target or unknown:
                        raise ValueError(f"OCR label loi {annotation_path}:{line_no}: {target!r}; {unknown}")
                self.samples.append((Path(image_root) / image_path, target))
        if not self.samples:
            raise ValueError(f"Dataset rong: {annotation_path}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, target = self.samples[index]
        with Image.open(path) as image:
            tensor = preprocess_image(image, self.image_height, self.image_width)
        if self.task == "strike":
            target = torch.tensor(target, dtype=torch.long)
        return tensor, target


def build_loaders(settings, ocr_config, codec, device, splits=("train", "val", "test"), training=True):
    datasets, eval_loaders, train_loaders = {}, {}, {}
    for task in ("ocr", "strike"):
        datasets[task] = {}
        eval_loaders[task] = {}
        for split in splits:
            dataset = JointDataset(
                getattr(settings, f"{task}_annotation_root"),
                getattr(settings, f"{task}_image_root"), split, task,
                int(ocr_config["train"]["image_height"]),
                int(ocr_config["train"]["image_width"]), codec.char_to_id,
            )
            datasets[task][split] = dataset
            kwargs = dict(batch_size=settings.batch_size, num_workers=settings.num_workers,
                          pin_memory=device.type == "cuda", drop_last=False)
            eval_loaders[task][split] = DataLoader(dataset, shuffle=False, **kwargs)
            if training and split == "train":
                train_loaders[task] = DataLoader(dataset, shuffle=True, **kwargs)
        print(task.upper(), {split: len(ds) for split, ds in datasets[task].items()})
    return train_loaders, eval_loaders
