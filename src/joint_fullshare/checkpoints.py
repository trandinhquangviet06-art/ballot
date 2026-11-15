"""Load/save CPU state_dict; live model stays on the requested device."""
from pathlib import Path
import json
import random
import sys
import numpy as np
import torch
from .config import PROJECT_ROOT
from .models import ShareBackboneOCRStrike


def select_device(requested):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu") if requested == "auto" else torch.device(requested)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Chi ho tro cpu/cuda cho benchmark va train nay")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA khong kha dung. Kiem tra GPU va ban PyTorch; --device cpu de dung CPU.")
    print("Device:", device, "| PyTorch:", torch.__version__)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        print("GPU:", torch.cuda.get_device_name(device))
    else:
        print("Dang dung CPU. --device cuda se bao loi thay vi tu chuyen sang CPU.")
    return device


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_weights(model, path):
    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=True)
    state = checkpoint.get("model_state_dict", checkpoint.get("state_dict", checkpoint))
    model.load_state_dict(state, strict=True)
    return checkpoint


def build_model(settings, device, checkpoint_path):
    for path in (settings.ocr_config, settings.ocr_weights, checkpoint_path):
        if not Path(path).is_file():
            raise FileNotFoundError(path)
    # predict.py imports `model.*` from the VietNameOCR source directory.
    sys.path.insert(0, str(PROJECT_ROOT / "VietNameOCR"))
    sys.path.insert(0, str(PROJECT_ROOT))
    from predict import VietNameOCR
    ocr = VietNameOCR(config_path=settings.ocr_config, weights_path=settings.ocr_weights, device=device)
    model = ShareBackboneOCRStrike(ocr.model)
    checkpoint = load_weights(model, checkpoint_path)
    config = ocr.config
    if "config" in checkpoint and checkpoint["config"] != config:
        raise ValueError("OCR config khac checkpoint. Dung dung config/vocab cua checkpoint.")
    model.to(device).eval()
    model.freeze_ocr(True)
    if model.ocr.head.ctc_head.ctc_proj.out_features != len(config["vocab"]) + 1:
        raise ValueError("Kich thuoc CTC head khong khop vocab")
    print("Loaded:", checkpoint_path)
    print("Model devices:", sorted({str(p.device) for p in model.parameters()}))
    return model, config


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def save_checkpoint(path, model, epoch, validation, ocr_config, settings):
    torch.save({
        "model_state_dict": {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()},
        "epoch": epoch,
        "config": ocr_config,
        "strike_label_names": ["Gach_Ten", "Ten"],
        "lambda_strike": settings.lambda_strike,
        "validation": validation,
        "settings": settings.to_dict(),
        "architecture": "ShareBackboneOCRStrike",
    }, path)
