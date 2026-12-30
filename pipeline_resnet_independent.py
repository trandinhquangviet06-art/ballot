import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import resnet18

from pipeline_convnext import (
    build_export_dataframe,
    collect_cells_from_manifests,
    evaluate_predictions,
    fix_row_numbering,
    load_candidates,
    measure_models_complexity,
    predict_convnext,
    predict_ocr_batch,
    sync_cuda,
)
from src.crop_img import DEFAULT_INPUT_DIR, HEADER_ROWS, INSET, run_crop

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass


# ============================================================
# 1. CẤU HÌNH (CHỈNH ĐƯỜNG DẪN TẠI ĐÂY KHI CHẠY TRÊN VS CODE)
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
STRIKE_CONFIDENCE_THRESHOLD = 0.9999
# Cắt 10 px mỗi cạnh ô tên trước nhánh Strike để bỏ vạch kẻ khung bảng còn sót
STRIKE_BORDER_TRIM_PX = 10
DEFAULT_DATA_ROOT = None
DEFAULT_OUTPUT_DIR = BASE_DIR / "outputs"

DEFAULT_OCR_SOURCE_ROOT = BASE_DIR / "VietNameOCR"
DEFAULT_OCR_CONFIG_PATH = BASE_DIR / "config_mobilenet_svtr_ctc.yml"
DEFAULT_CANDIDATE_PATH = BASE_DIR / "kịch bản 2(1 cột)"/"kịch bản 2(1 cột)"/"candidate_1cot.txt"
DEFAULT_GROUND_TRUTH_PATH = BASE_DIR / "kịch bản 2(1 cột)"/"kịch bản 2(1 cột)"/ "ground_truth.xlsx"

PRINT_EACH_CELL = True

DEFAULT_OCR_WEIGHTS_PATH = BASE_DIR / "models" / "mobilenet_svtr_ctc_finetuned.pth"
DEFAULT_STRIKE_CHECKPOINT_PATH = (
    BASE_DIR / "models" / "best_independent_resnet18_strike_optim.pt"
)
DEFAULT_X_CHECKPOINT_PATH = (
    BASE_DIR / "models" / "best_independent_resnet18_x_optim.pt"
)

BATCH_SIZE = 32
BACKBONE_LABEL = "ResNet18-Indep"
ERROR_PREFIX = "error_analysis_resnet_indep"


# ============================================================
# 2. MÔ HÌNH RESNET-18 ĐỘC LẬP & HÀM NẠP CHECKPOINT
# ============================================================

class IndependentResNet18(nn.Module):
    def __init__(self, num_classes, dropout=0.2):
        super().__init__()
        backbone = resnet18(weights=None)
        self.stem_to_layer3 = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1,
            backbone.layer2,
            backbone.layer3,
        )
        self.layer4 = backbone.layer4
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(512, num_classes),
        )

    def forward(self, images):
        features = self.stem_to_layer3(images)
        features = self.layer4(features)
        features = self.pool(features).flatten(1)
        return self.head(features)


def load_independent_resnet18(checkpoint_path, expected_task, expected_classes, device):
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    if not {"model_state_dict", "config"}.issubset(checkpoint):
        raise ValueError(
            f"Checkpoint {checkpoint_path} phải chứa model_state_dict và config."
        )

    ckpt_task = checkpoint.get("task")
    if ckpt_task is not None and ckpt_task != expected_task:
        raise ValueError(
            f"Checkpoint {checkpoint_path} thuộc task '{ckpt_task}', "
            f"nhưng đang load cho '{expected_task}'."
        )

    cfg = checkpoint["config"]
    dropout = float(cfg.get("dropout", 0.2))
    mapping = {
        name: int(index)
        for name, index in cfg["class_to_idx"][expected_task].items()
    }

    if (
        set(mapping) != expected_classes
        or set(mapping.values()) != set(range(len(expected_classes)))
    ):
        raise ValueError(f"Mapping không hợp lệ cho {expected_task}: {mapping}")

    model = IndependentResNet18(
        num_classes=len(expected_classes),
        dropout=dropout,
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model = model.to(device).eval()

    meta = {
        "epoch": checkpoint.get("epoch"),
        "class_to_idx": mapping,
        "idx_to_class": {index: name for name, index in mapping.items()},
        "target_size": tuple(int(v) for v in cfg["image_size"][expected_task]),
        "mean": cfg["mean"],
        "std": cfg["std"],
    }
    del checkpoint
    return model, meta


# ============================================================
# 3. CHẠY TOÀN BỘ PIPELINE
# ============================================================

def run_pipeline(
    input_dir=DEFAULT_INPUT_DIR,
    data_root=DEFAULT_DATA_ROOT,
    ocr_source_root=DEFAULT_OCR_SOURCE_ROOT,
    ocr_config_path=DEFAULT_OCR_CONFIG_PATH,
    ocr_weights_path=DEFAULT_OCR_WEIGHTS_PATH,
    strike_checkpoint_path=DEFAULT_STRIKE_CHECKPOINT_PATH,
    x_checkpoint_path=DEFAULT_X_CHECKPOINT_PATH,
    candidate_path=DEFAULT_CANDIDATE_PATH,
    ground_truth_path=DEFAULT_GROUND_TRUTH_PATH,
    output_dir=DEFAULT_OUTPUT_DIR,
    batch_size=BATCH_SIZE,
    print_each_cell=PRINT_EACH_CELL,
    strike_border_trim_px=STRIKE_BORDER_TRIM_PX,
):
    total_start = time.perf_counter()
    output_dir = Path(output_dir)

    if data_root is None:
        crop_start = time.perf_counter()
        data_root = run_crop(
            input_dir=input_dir,
            output_root=output_dir,
            header_rows=HEADER_ROWS,
            inset=INSET,
        )
        crop_elapsed = time.perf_counter() - crop_start
    else:
        data_root = Path(data_root)
        crop_elapsed = 0.0

    infer_start = time.perf_counter()

    ocr_source_root = Path(ocr_source_root)
    ocr_config_path = Path(ocr_config_path)
    ocr_weights_path = Path(ocr_weights_path)
    strike_checkpoint_path = Path(strike_checkpoint_path)
    x_checkpoint_path = Path(x_checkpoint_path)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    if not data_root.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục crop: {data_root}")

    if not ocr_source_root.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục VietNameOCR: {ocr_source_root}")

    for path in (
        BASE_DIR / "predict.py",
        ocr_config_path,
        ocr_weights_path,
        strike_checkpoint_path,
        x_checkpoint_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(f"Kiểm tra đường dẫn: {path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    print("Device:", device)
    print("Ảnh crop:", data_root)

    # 1. Load OCR fine-tune
    ocr_source_str = str(ocr_source_root.resolve())
    if ocr_source_str not in sys.path:
        sys.path.insert(0, ocr_source_str)

    from predict import VietNameOCR

    ocr = VietNameOCR(
        config_path=str(ocr_config_path),
        weights_path=str(ocr_weights_path),
        device=device,
    )
    ocr.model.eval()
    print("Đã load OCR fine-tune.")
    print("OCR device:", next(ocr.model.parameters()).device)
    print("OCR input H × W:", ocr.img_height, ocr.img_width)

    # 2. Load 2 mô hình ResNet-18 độc lập (Strike & X)
    strike_model, strike_meta = load_independent_resnet18(
        checkpoint_path=strike_checkpoint_path,
        expected_task="strike",
        expected_classes={"strike", "normal"},
        device=device,
    )
    x_model, x_meta = load_independent_resnet18(
        checkpoint_path=x_checkpoint_path,
        expected_task="x",
        expected_classes={"blank", "x_cancelled", "x_mark"},
        device=device,
    )

    class_to_idx = {
        "strike": strike_meta["class_to_idx"],
        "x": x_meta["class_to_idx"],
    }
    idx_to_class = {
        "strike": strike_meta["idx_to_class"],
        "x": x_meta["idx_to_class"],
    }
    image_size = {
        "strike": strike_meta["target_size"],
        "x": x_meta["target_size"],
    }

    print(f"Đã load {BACKBONE_LABEL} (Strike & X).")
    print("Best epoch (Strike / X):", strike_meta["epoch"], "/", x_meta["epoch"])
    print("Mapping:", class_to_idx)
    print("Input H × W:", image_size)
    print(f"Strike border trim: {strike_border_trim_px} px")

    complexity_rows = measure_models_complexity(
        strike_model=strike_model,
        x_model=x_model,
        image_size=image_size,
        ocr_obj=ocr,
        device=device,
        backbone_label=BACKBONE_LABEL,
    )

    normalize_strike = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=strike_meta["mean"], std=strike_meta["std"]),
    ])
    normalize_x = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=x_meta["mean"], std=x_meta["std"]),
    ])

    # 3. Đọc danh sách ô từ manifest.json
    name_cells, mark_cells = collect_cells_from_manifests(data_root)

    # 4. Predict X, Strike và OCR
    sync_cuda(device)
    t0 = time.perf_counter()
    x_predictions = predict_convnext(
        model=x_model,
        cell_list=mark_cells,
        task="x",
        idx_to_class=idx_to_class,
        image_size=image_size,
        normalize_tensor=normalize_x,
        backbone_label=BACKBONE_LABEL,
        batch_size=batch_size,
        print_each_cell=print_each_cell,
    )
    sync_cuda(device)
    t_x = time.perf_counter() - t0

    sync_cuda(device)
    t0 = time.perf_counter()
    strike_predictions = predict_convnext(
        model=strike_model,
        cell_list=name_cells,
        task="strike",
        idx_to_class=idx_to_class,
        image_size=image_size,
        normalize_tensor=normalize_strike,
        backbone_label=BACKBONE_LABEL,
        batch_size=batch_size,
        print_each_cell=print_each_cell,
        strike_threshold=STRIKE_CONFIDENCE_THRESHOLD,
        border_trim_px=strike_border_trim_px,
    )
    sync_cuda(device)
    t_strike = time.perf_counter() - t0

    sync_cuda(device)
    t0 = time.perf_counter()
    ocr_predictions = predict_ocr_batch(
        ocr=ocr,
        cell_list=name_cells,
        batch_size=batch_size,
    )
    sync_cuda(device)
    t_ocr = time.perf_counter() - t0
    print("Đã predict xong OCR, Strike và X.")

    # 5. Đối chiếu tên ứng viên & xuất CSV
    sync_cuda(device)
    t0 = time.perf_counter()
    candidate_store = load_candidates(candidate_path)

    export_df = build_export_dataframe(
        name_cells=name_cells,
        strike_predictions=strike_predictions,
        x_predictions=x_predictions,
        ocr_predictions=ocr_predictions,
        candidate_store=candidate_store,
        use_strike_override=False,
    )

    fixed_df = fix_row_numbering(export_df)
    out_path_fixed = output_dir / (
        "predictions_resnet_indep_"
        + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        + "_fixed.csv"
    )
    fixed_df.to_csv(out_path_fixed, index=False, encoding="utf-8-sig")
    print("\n--- Bảng predictions_fixed (kết quả chính thức) ---")
    print(fixed_df)
    print("Đã lưu file kết quả:", out_path_fixed)
    t_post = time.perf_counter() - t0

    infer_elapsed = time.perf_counter() - infer_start
    total_elapsed = time.perf_counter() - total_start

    timing_dict = {
        "crop_sec": crop_elapsed,
        "strike_sec": t_strike,
        "x_sec": t_x,
        "ocr_sec": t_ocr,
        "postprocess_sec": t_post,
        "total_inference_sec": infer_elapsed,
        "total_pipeline_sec": total_elapsed,
    }

    print("\n========== THỜI GIAN THỰC THI ==========")
    if crop_elapsed > 0:
        print(f"1. Crop ảnh (crop_img):    {crop_elapsed:.2f} giây")
    print(f"2. Dự đoán & xuất CSV:     {infer_elapsed:.2f} giây")
    print(f"Tổng thời gian toàn trình: {total_elapsed:.2f} giây")

    print("\n========== ĐỘ PHỨC TẠP MÔ HÌNH ==========")
    print(
        pd.DataFrame(complexity_rows)
        .drop(columns=["_macs_raw", "_flops_raw"])
        .to_string(index=False)
    )

    # 6. Đánh giá với Ground Truth
    if ground_truth_path is not None:
        evaluate_predictions(
            pred_path=out_path_fixed,
            ground_truth_path=ground_truth_path,
            output_dir=output_dir,
            timing_dict=timing_dict,
            complexity_rows=complexity_rows,
            backbone_label=BACKBONE_LABEL,
            error_prefix=ERROR_PREFIX,
        )
    return out_path_fixed


def main():
    parser = argparse.ArgumentParser(
        description="Pipeline dự đoán OCR, Strike, X (2 ResNet-18 độc lập)."
    )
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--ocr-source-root", type=Path, default=DEFAULT_OCR_SOURCE_ROOT)
    parser.add_argument("--ocr-config", type=Path, default=DEFAULT_OCR_CONFIG_PATH)
    parser.add_argument("--ocr-weights", type=Path, default=DEFAULT_OCR_WEIGHTS_PATH)
    parser.add_argument(
        "--strike-checkpoint",
        type=Path,
        default=DEFAULT_STRIKE_CHECKPOINT_PATH,
    )
    parser.add_argument(
        "--x-checkpoint",
        type=Path,
        default=DEFAULT_X_CHECKPOINT_PATH,
    )
    parser.add_argument("--candidate-path", type=Path, default=DEFAULT_CANDIDATE_PATH)
    parser.add_argument("--ground-truth", type=Path, default=DEFAULT_GROUND_TRUTH_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--no-print-each-cell", action="store_true")
    parser.add_argument(
        "--strike-border-trim",
        type=int,
        default=STRIKE_BORDER_TRIM_PX,
        help="Số pixel cắt bớt mỗi cạnh ảnh ô tên trước nhánh Strike (0 để tắt)",
    )
    parser.add_argument(
        "--eval-pred",
        type=Path,
        default=None,
        help="Chỉ chạy đánh giá trên file predictions_resnet_indep_*_fixed.csv đã có sẵn",
    )
    args = parser.parse_args()

    if args.eval_pred is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        evaluate_predictions(
            pred_path=args.eval_pred,
            ground_truth_path=args.ground_truth,
            output_dir=args.output_dir,
            backbone_label=BACKBONE_LABEL,
            error_prefix=ERROR_PREFIX,
        )
        return

    run_pipeline(
        input_dir=args.input_dir,
        data_root=args.data_root,
        ocr_source_root=args.ocr_source_root,
        ocr_config_path=args.ocr_config,
        ocr_weights_path=args.ocr_weights,
        strike_checkpoint_path=args.strike_checkpoint,
        x_checkpoint_path=args.x_checkpoint,
        candidate_path=args.candidate_path,
        ground_truth_path=args.ground_truth,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        print_each_cell=not args.no_print_each_cell,
        strike_border_trim_px=args.strike_border_trim,
    )


if __name__ == "__main__":
    main()
