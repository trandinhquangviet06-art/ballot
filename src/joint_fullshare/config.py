"""Duong dan local va hyperparameters giong notebook Kaggle."""
from dataclasses import asdict, dataclass
from pathlib import Path
import argparse


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class Settings:
    ocr_config: Path = PROJECT_ROOT / "config_mobilenet_svtr_ctc.yml"
    ocr_weights: Path = PROJECT_ROOT / "models/mobilenet_svtr_ctc.pth"
    frozen_checkpoint: Path = PROJECT_ROOT / "models/fullshare_frozen.pth"
    ocr_annotation_root: Path = PROJECT_ROOT / "dataset"
    ocr_image_root: Path = PROJECT_ROOT / "dataset"
    strike_annotation_root: Path = PROJECT_ROOT / "strike/train_data"
    strike_image_root: Path = PROJECT_ROOT / "strike/train_data"
    output_root: Path = PROJECT_ROOT / "runs"
    device: str = "auto"
    epochs: int = 25
    batch_size: int = 32
    num_workers: int = 4
    lr_ocr: float = 1e-5
    lr_strike: float = 1e-4
    weight_decay: float = 1e-4
    lambda_strike: float = 1.0
    max_grad_norm: float = 1.0
    max_ocr_em_drop_pp: float = 2.0
    max_ocr_cer_rise_pp: float | None = None
    seed: int = 42

    def to_dict(self):
        return {key: str(value) if isinstance(value, Path) else value
                for key, value in asdict(self).items()}

    def validate(self):
        if self.epochs < 1 or self.batch_size < 1 or self.num_workers < 0:
            raise ValueError("epochs/batch_size >= 1; num_workers >= 0")
        if min(self.lr_ocr, self.lr_strike, self.max_grad_norm) <= 0:
            raise ValueError("Learning rates va max_grad_norm phai > 0")
        if min(self.lambda_strike, self.weight_decay, self.max_ocr_em_drop_pp) < 0:
            raise ValueError("Loss weight, weight_decay va EM drop phai >= 0")
        if self.max_ocr_cer_rise_pp is not None and self.max_ocr_cer_rise_pp < 0:
            raise ValueError("CER rise phai >= 0")


def make_parser(description):
    parser = argparse.ArgumentParser(description=description)
    defaults = Settings()
    path_names = (
        "ocr_config", "ocr_weights", "frozen_checkpoint", "ocr_annotation_root",
        "ocr_image_root", "strike_annotation_root", "strike_image_root", "output_root",
    )
    for name in path_names:
        parser.add_argument("--" + name.replace("_", "-"), type=Path, default=getattr(defaults, name))
    parser.add_argument("--device", default=defaults.device, help="auto, cpu, cuda, cuda:0")
    for name in ("epochs", "batch_size", "num_workers", "seed"):
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=getattr(defaults, name))
    for name in ("lr_ocr", "lr_strike", "weight_decay", "lambda_strike", "max_grad_norm",
                 "max_ocr_em_drop_pp", "max_ocr_cer_rise_pp"):
        parser.add_argument("--" + name.replace("_", "-"), type=float, default=getattr(defaults, name))
    parser.add_argument("--benchmark", action="store_true", help="Do them FLOPs/MACs/latency sau eval")
    return parser


def settings_from_args(args):
    settings = Settings(**{name: getattr(args, name) for name in Settings.__dataclass_fields__})
    settings.validate()
    return settings
