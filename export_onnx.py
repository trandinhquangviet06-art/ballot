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
class ResNetMultiTaskWrapper(nn.Module):
    def __init__(self, model: PartialSharingResNet18):
        super().__init__()
        self.model = model

    def forward(self, images: torch.Tensor):
        features = self.model.shared(images)
        strike_features = self.model.pool(self.model.strike_tail(features)).flatten(1)
        strike_logits = self.model.strike_head(strike_features)
        x_features = self.model.pool(self.model.x_tail(features)).flatten(1)
        x_logits = self.model.x_head(x_features)
        return strike_logits, x_logits


def verify_multitask_onnx(
    onnx_path: Path,
    resnet_model: PartialSharingResNet18,
    dummy_strike: torch.Tensor,
    dummy_x: torch.Tensor,
):
    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    with torch.inference_mode():
        pt_strike = resnet_model(dummy_strike, task="strike").cpu().numpy()
        pt_x = resnet_model(dummy_x, task="x").cpu().numpy()
    ort_strike = session.run(["strike_logits"], {"input": dummy_strike.cpu().numpy()})[0]
    ort_x = session.run(["x_logits"], {"input": dummy_x.cpu().numpy()})[0]
    diff_strike = float(np.max(np.abs(pt_strike - ort_strike)))
    diff_x = float(np.max(np.abs(pt_x - ort_x)))
    print(
        f"[OK] {onnx_path.name} | "
        f"Max diff strike: {diff_strike:.6f} | Max diff x: {diff_x:.6f}"
    )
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
    use_dsbn = resnet_config.get(
        "use_task_specific_bn",
        any(".bns." in k for k in checkpoint["model_state_dict"].keys()),
    )
    if use_dsbn:
        raise ValueError(
            "Checkpoint đang bật TaskSpecificBatchNorm2d (DSBN); không thể gộp chung "
            "1 nhánh shared trong resnet18_multitask_fp32.onnx."
        )
    resnet_model = PartialSharingResNet18(
        pretrained=False,
        dropout=float(resnet_config.get("dropout", 0.2)),
        use_task_specific_bn=False,
    )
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
    mt_wrapper = ResNetMultiTaskWrapper(resnet_model).eval()
    dummy_mt = torch.randn(2, 3, h_x, w_x, device=device)
    mt_onnx_path = ONNX_OUT_DIR / "resnet18_multitask_fp32.onnx"
    stale_mt_data = ONNX_OUT_DIR / "resnet18_multitask_fp32.onnx.data"
    if stale_mt_data.is_file():
        stale_mt_data.unlink()
    torch.onnx.export(
        mt_wrapper,
        dummy_mt,
        str(mt_onnx_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["strike_logits", "x_logits"],
        dynamic_axes={
            "input": {0: "batch_size", 2: "height", 3: "width"},
            "strike_logits": {0: "batch_size"},
            "x_logits": {0: "batch_size"},
        },
        dynamo=False,
    )
    verify_multitask_onnx(
        mt_onnx_path,
        resnet_model,
        torch.randn(2, 3, h_s, w_s, device=device),
        torch.randn(2, 3, h_x, w_x, device=device),
    )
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

        quantize_pairs = (
            (mt_onnx_path, ONNX_OUT_DIR / "resnet18_multitask_int8.onnx"),
            (ocr_onnx_path, ONNX_OUT_DIR / "vietnameocr_int8.onnx"),
        )
        for src_path, int8_path in quantize_pairs:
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