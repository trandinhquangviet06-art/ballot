import json
import sys
from pathlib import Path
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn

from pipeline import (
    BASE_DIR,
    DEFAULT_OCR_CONFIG_PATH,
    DEFAULT_OCR_SOURCE_ROOT,
    DEFAULT_OCR_WEIGHTS_PATH,
    DEFAULT_RESNET_CHECKPOINT_PATH,
    PartialSharingResNet18
)
ONNX_OUT_DIR = BASE_DIR / "models_onnx"
class ResNetStrikeWrapper(nn.Module):
    def __init__(self, model: PartialSharingResNet18):
        super().__init__()
        self.model = model
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.model(images, task="strike")
class ResNetXWrapper(nn.Module):
    def __init__(self, model: PartialSharingResNet18):
        super().__init__()
        self.model = model

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.model(images, task="x")
def verify_onnx_output(onnx_path: Path, torch_module: nn.Module, dummy_input: torch.Tensor):
    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)
    with torch.inference_mode():
        pt_out = torch_module(dummy_input).cpu().numpy()
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = session.run(None, {"input": dummy_input.cpu().numpy()})[0]
    max_diff = float(np.max(np.abs(pt_out - ort_out)))
    print(f"[OK] {onnx_path.name} | Max diff vs PyTorch: {max_diff:.6f}")

def main():
    ONNX_OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")
    checkpoint = torch.load(
        DEFAULT_RESNET_CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True,
    )
    resnet_config = checkpoint["config"]
    resnet_model = PartialSharingResNet18(dropout=float(resnet_config.get("dropout", 0.2)))
    resnet_model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    resnet_model.to(device).eval()
    image_size = resnet_config["image_size"]
    meta_out = {
        "class_to_idx": resnet_config["class_to_idx"],
        "image_size": resnet_config["image_size"],
        "mean": resnet_config["mean"],
        "std": resnet_config["std"],
    }
    (ONNX_OUT_DIR / "resnet_meta.json").write_text(
        json.dumps(meta_out, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    h_s, w_s = int(image_size["strike"][0]), int(image_size["strike"][1])
    h_x, w_x = int(image_size["x"][0]), int(image_size["x"][1])
    strike_wrapper = ResNetStrikeWrapper(resnet_model).eval()
    dummy_strike = torch.randn(1, 3, h_s, w_s, device=device)
    strike_onnx_path = ONNX_OUT_DIR / "resnet_strike_final.onnx"
    torch.onnx.export(
        strike_wrapper,
        dummy_strike,
        str(strike_onnx_path),
        export_params=True,
        opset_version=18,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
    )
    verify_onnx_output(strike_onnx_path, strike_wrapper, dummy_strike)
    x_wrapper = ResNetXWrapper(resnet_model).eval()
    dummy_x = torch.randn(1, 3, h_x, w_x, device=device)
    x_onnx_path = ONNX_OUT_DIR / "resnet_x_final.onnx"

    torch.onnx.export(
        x_wrapper,
        dummy_x,
        str(x_onnx_path),
        export_params=True,
        opset_version=18,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
    )
    verify_onnx_output(x_onnx_path, x_wrapper, dummy_x)
    ocr_source_str = str(DEFAULT_OCR_SOURCE_ROOT.resolve())
    if ocr_source_str not in sys.path:
        sys.path.insert(0, ocr_source_str)
    from predict import VietNameOCR
    ocr = VietNameOCR(
        config_path=str(DEFAULT_OCR_CONFIG_PATH),
        weights_path=str(DEFAULT_OCR_WEIGHTS_PATH),
        device=device,
    )
    ocr.model.eval()
    # Dùng batch=2 + dynamo=False để chiều batch_size động hoạt động chuẩn ở mọi kích thước lô (1..32+)
    dummy_ocr = torch.randn(2, 3, int(ocr.img_height), int(ocr.img_width), device=device)
    ocr_onnx_path = ONNX_OUT_DIR / "vietnameocr.onnx"
    stale_ocr_data = ONNX_OUT_DIR / "vietnameocr.onnx.data"
    if stale_ocr_data.is_file():
        stale_ocr_data.unlink()
    torch.onnx.export(
        ocr.model,
        dummy_ocr,
        str(ocr_onnx_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
        dynamo=False,
    )
    verify_onnx_output(ocr_onnx_path, ocr.model, dummy_ocr)
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        for src_path in (strike_onnx_path, x_onnx_path, ocr_onnx_path):
            int8_path = src_path.with_name(f"{src_path.stem}_int8.onnx")
            quantize_dynamic(
                model_input=str(src_path),
                model_output=str(int8_path),
                weight_type=QuantType.QUInt8,
            )
            print(f"[OK] Đã tạo bản INT8: {int8_path.name}")
    except Exception as e:
        print(f"[Bỏ qua INT8] {e}")
if __name__ == "__main__":
    main()