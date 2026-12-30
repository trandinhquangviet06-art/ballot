import argparse
import json
import re
import sys
import time
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torchvision import transforms
from torchvision.models import convnext_small, convnext_tiny
from tqdm import tqdm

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
DEFAULT_DATA_ROOT = None
DEFAULT_OUTPUT_DIR = BASE_DIR / "outputs"

# Thư mục chứa package model/ của VietNameOCR (predict.py nằm ở BASE_DIR)
DEFAULT_OCR_SOURCE_ROOT = BASE_DIR / "VietNameOCR"

# YAML đúng với lần fine-tune OCR.
DEFAULT_OCR_CONFIG_PATH = BASE_DIR / "config_mobilenet_svtr_ctc.yml"
DEFAULT_CANDIDATE_PATH = BASE_DIR / "kich ban 3" / "kich ban 3 (2 cot)"/ "candidate_2cot.txt"

# Đường dẫn file Ground Truth (.csv hoặc .xlsx, không có header)
DEFAULT_GROUND_TRUTH_PATH = BASE_DIR / "kich ban 3" / "kich ban 3 (2 cot)" / "ground_truth.xlsx"

# True: in nhãn và điểm softmax của từng ô.
PRINT_EACH_CELL = True

DEFAULT_OCR_WEIGHTS_PATH = BASE_DIR / "models" / "mobilenet_svtr_ctc_finetuned.pth"
DEFAULT_STRIKE_CHECKPOINT_PATH = (
    BASE_DIR / "models" / "best_convnext_small_strike_final.pt"
)
DEFAULT_X_CHECKPOINT_PATH = (
    BASE_DIR / "models" / "best_convnext_small_x_final.pt"
)

BATCH_SIZE = 32


# ============================================================
# 2. MÔ HÌNH CONVNEXT ĐỘC LẬP (STRIKE & X)
# ============================================================

class IndependentConvNeXt(nn.Module):
    def __init__(self, num_classes, backbone_name="convnext_small", dropout=0.2):
        super().__init__()

        # Checkpoint chứa đủ trọng số, không tải ImageNet.
        if backbone_name == "convnext_small":
            backbone = convnext_small(weights=None)
        elif backbone_name == "convnext_tiny":
            backbone = convnext_tiny(weights=None)
        else:
            raise ValueError(f"Không hỗ trợ backbone: {backbone_name}")

        self.features = backbone.features
        self.avgpool = backbone.avgpool

        # Giữ nguyên LayerNorm2d (classifier[0]) và Flatten (classifier[1]) của ConvNeXt
        in_features = backbone.classifier[2].in_features
        self.norm_flatten = nn.Sequential(
            backbone.classifier[0],
            backbone.classifier[1],
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = self.norm_flatten(x)
        return self.head(x)


# ============================================================
# 3. TIỀN XỬ LÝ ẢNH & DỰ ĐOÁN
# ============================================================

def open_rgb(image_or_path):
    if isinstance(image_or_path, (str, Path)):
        with Image.open(image_or_path) as image:
            return ImageOps.exif_transpose(image).convert("RGB")

    if isinstance(image_or_path, Image.Image):
        return ImageOps.exif_transpose(image).convert("RGB")

    raise TypeError("Đầu vào phải là đường dẫn hoặc ảnh PIL.")


def preprocess_image(image_or_path, task, image_size, normalize_tensor, device=None, border_trim_px=0):
    """
    ConvNeXt: letterbox trắng, căn giữa, Normalize.
    Trả về [1, 3, H, W].
    """
    if task not in image_size:
        raise ValueError("task phải là 'strike' hoặc 'x'.")

    image = open_rgb(image_or_path)

    if border_trim_px > 0:
        w, h = image.size
        pad = min(int(border_trim_px), max(0, (w - 8) // 2), max(0, (h - 8) // 2))
        if pad > 0:
            image = image.crop((pad, pad, w - pad, h - pad))

    target_h, target_w = image_size[task]
    src_w, src_h = image.size

    scale = min(target_w / src_w, target_h / src_h)

    new_w = min(target_w, max(1, round(src_w * scale)))
    new_h = min(target_h, max(1, round(src_h * scale)))

    resized = image.resize(
        (new_w, new_h),
        Image.Resampling.BICUBIC,
    )

    canvas = Image.new(
        "RGB",
        (target_w, target_h),
        color=(255, 255, 255),
    )

    canvas.paste(
        resized,
        (
            (target_w - new_w) // 2,
            (target_h - new_h) // 2,
        ),
    )

    tensor = normalize_tensor(canvas).unsqueeze(0)

    if device is not None:
        tensor = tensor.to(device)

    return tensor


@torch.inference_mode()
def predict_ocr(ocr, image_path):
    """
    preprocess của tác giả -> model -> decode_greedy.
    """
    image = open_rgb(image_path)

    processed = ocr.preprocess_image(image)

    inputs = torch.from_numpy(
        np.ascontiguousarray(processed, dtype=np.float32)
    ).unsqueeze(0).to(ocr.device)

    logits = ocr.model(inputs)
    return ocr.decode_greedy(logits[0])


@torch.inference_mode()
def predict_ocr_batch(ocr, cell_list, batch_size=BATCH_SIZE):
    predictions = {}
    ocr.model.eval()

    for start in tqdm(
        range(0, len(cell_list), batch_size),
        desc="OCR fine-tune",
    ):
        batch_cells = cell_list[start:start + batch_size]
        if not batch_cells:
            continue

        batch_arr = np.stack([
            np.ascontiguousarray(
                ocr.preprocess_image(open_rgb(cell["path"])),
                dtype=np.float32,
            )
            for cell in batch_cells
        ], axis=0)
        inputs = torch.from_numpy(batch_arr).to(ocr.device)
        logits = ocr.model(inputs)

        for cell, logit_2d in zip(batch_cells, logits):
            text = ocr.decode_greedy(logit_2d)
            if not isinstance(text, str):
                raise TypeError("predict_ocr_batch phải trả về chuỗi tên.")
            predictions[cell_key(cell)] = text

    return predictions


def cell_key(cell):
    return (
        cell["ballot_id"],
        cell["row"],
        cell["category"],
    )


@torch.inference_mode()
def predict_convnext(
    model,
    cell_list,
    task,
    idx_to_class,
    image_size,
    normalize_tensor,
    backbone_label="ConvNeXt",
    batch_size=BATCH_SIZE,
    print_each_cell=PRINT_EACH_CELL,
    strike_threshold=None,
    border_trim_px=0,
):
    predictions = {}
    model.eval()
    threshold = (
        STRIKE_CONFIDENCE_THRESHOLD
        if strike_threshold is None
        else strike_threshold
    )

    model_device = next(model.parameters()).device

    for start in tqdm(
        range(0, len(cell_list), batch_size),
        desc=f"{backbone_label} / {task}",
    ):
        batch_cells = cell_list[start:start + batch_size]

        inputs = torch.cat([
            preprocess_image(
                cell["path"],
                task=task,
                image_size=image_size,
                normalize_tensor=normalize_tensor,
                border_trim_px=border_trim_px,
            )
            for cell in batch_cells
        ], dim=0).to(model_device)

        logits = model(inputs)

        expected_shape = (
            len(batch_cells),
            len(idx_to_class[task]),
        )

        if tuple(logits.shape) != expected_shape:
            raise ValueError(
                f"{task}: logits {tuple(logits.shape)}, "
                f"cần {expected_shape}."
            )

        if not torch.isfinite(logits).all().item():
            raise RuntimeError(f"{task}: logits có NaN/Inf.")

        probabilities = logits.float().softmax(dim=1).cpu()
        labels = probabilities.argmax(dim=1).tolist()

        for cell, label_id, probability_row in zip(
            batch_cells,
            labels,
            probabilities.tolist(),
        ):
            probs = {
                idx_to_class[task][index]: float(value)
                for index, value in enumerate(probability_row)
            }

            if task == "strike":
                label = (
                    "strike"
                    if probs["strike"] >= threshold
                    else "normal"
                )
            else:
                label = idx_to_class[task][label_id]

            predictions[cell_key(cell)] = {
                "label": label,
                "confidence": probs[label],
                "probs": probs,
            }

            if print_each_cell:
                detail = " | ".join(
                    f"{name}={100 * value:.2f}%"
                    for name, value in probs.items()
                )

                tqdm.write(
                    f"{cell['file']} -> {label} | {detail}"
                )

    return predictions


# ============================================================
# 4. ĐỐI CHIẾU TÊN ỨNG VIÊN & QUY TẮC HẬU XỬ LÝ
# ============================================================

STRIKE_OVERRIDE_SIMILARITY = 99.9999
RULE_DESCRIPTION = {
    "missing_or_no_x_cells": "Không có hoặc thiếu ô X",
    "single_agree_col": "Phiếu 1 cột Đồng ý: X → agree, trống hoặc hủy → disagree",
    "both_x_keep_agree": "Hai X: giữ Đồng ý, hủy Không đồng ý",
    "both_x_keep_disagree": "Hai X: hủy Đồng ý, giữ Không đồng ý",
    "both_x_equal_check": "Hai X đồng điểm — cần kiểm tra",
    "blank_cancel_to_x": "Blank + cancelled: đổi cancelled thành X",
    "cancel_blank_to_x": "Cancelled + blank: đổi cancelled thành X",
    "unchanged": "Giữ nguyên",
}

STRIKE_DISPLAY = {
    "strike": "Gach_Ten",
    "normal": "Ten",
}


def normalize_name(text):
    text = unicodedata.normalize("NFC", text)
    return " ".join(text.casefold().split())


def load_candidates(candidate_path):
    """
    Hỗ trợ cả 2 định dạng candidate.txt:
    1. Phân nhóm theo phiếu: [3645] hoặc [3.1] ở đầu mỗi nhóm.
    2. Danh sách phẳng truyền thống (không có header [...]).
    """
    candidates_by_ballot = {}
    global_names = []
    global_norm = []
    global_seen = set()

    if candidate_path is not None:
        candidate_path = Path(candidate_path)

    if candidate_path is not None and candidate_path.is_file():
        current_key = None
        for raw_line in candidate_path.read_text(encoding="utf-8-sig").splitlines():
            line = unicodedata.normalize("NFC", raw_line).strip()
            if not line or line.startswith("#"):
                continue

            # Nhận diện dòng phân tách phiếu: [3645] hoặc [IMG_3645] hoặc [3.1]
            if line.startswith("[") and line.endswith("]"):
                key = line[1:-1].strip()
                key = re.sub(r"(?i)^img_", "", key)
                current_key = key
                candidates_by_ballot.setdefault(current_key, ([], [], set()))
                continue

            norm = normalize_name(line)
            if current_key is not None:
                names_list, norm_list, seen_set = candidates_by_ballot[current_key]
                if norm not in seen_set:
                    seen_set.add(norm)
                    names_list.append(line)
                    norm_list.append(norm)
            else:
                if norm not in global_seen:
                    global_seen.add(norm)
                    global_names.append(line)
                    global_norm.append(norm)

    # Bỏ set khỏi tuple để trả về (names, normalized) gọn nhẹ
    cleaned_map = {
        k: (v[0], v[1]) for k, v in candidates_by_ballot.items() if v[0]
    }

    if cleaned_map:
        total_items = sum(len(v[0]) for v in cleaned_map.values())
        print(f"Đối chiếu theo từng phiếu: {len(cleaned_map)} nhóm phiếu ({total_items} lượt tên).")
    elif global_names:
        print(f"Đối chiếu danh sách chung với {len(global_names)} tên ứng viên.")
    else:
        print("Không có file candidate hoặc danh sách rỗng → giữ nguyên tên OCR.")

    return {
        "by_ballot": cleaned_map,
        "global": (global_names, global_norm),
    }


def name_similarity(a, b):
    """
    Đầu vào đã normalize.
    Điểm = 100 * (1 - khoảng cách / độ dài lớn nhất).
    """
    previous = list(range(len(b) + 1))

    for i, char_a in enumerate(a, start=1):
        current = [i]

        for j, char_b in enumerate(b, start=1):
            current.append(min(
                current[-1] + 1,                       # thêm ký tự
                previous[j] + 1,                       # xóa ký tự
                previous[j - 1] + (char_a != char_b),  # thay
            ))

        previous = current

    distance = previous[-1]

    return 100.0 * (
        1.0 - distance / max(len(a), len(b), 1)
    )


def get_candidates_for_ballot(ballot_id, candidate_store):
    by_ballot = candidate_store["by_ballot"]
    if by_ballot:
        clean_id = re.sub(r"(?i)^img_", "", str(ballot_id).strip())
        # 1. Tìm khớp chính xác mã phiếu (vd: "3645" hoặc "3.1")
        if clean_id in by_ballot:
            return by_ballot[clean_id]
        # 2. Fallback sang mã phiếu gốc trước dấu chấm (vd: "3.1" -> "3")
        base_id = clean_id.split(".")[0]
        if base_id in by_ballot:
            return by_ballot[base_id]
        # Không tìm thấy nhóm của phiếu này
        return [], []

    return candidate_store["global"]


def match_candidate(raw_text, candidate_names, candidate_normalized):
    if not candidate_names:
        return {
            "name": raw_text,
            "similarity": None,
            "status": "Không có danh sách ứng viên cho phiếu này — giữ OCR",
        }

    normalized_text = normalize_name(raw_text)
    if not normalized_text:
        return {
            "name": raw_text,
            "similarity": None,
            "status": "OCR rỗng — cần kiểm tra",
        }

    scores = [
        name_similarity(normalized_text, candidate)
        for candidate in candidate_normalized
    ]

    best_index = max(range(len(scores)), key=lambda index: scores[index])
    best_score = scores[best_index]

    tied_indices = [
        index
        for index, score in enumerate(scores)
        if abs(score - best_score) < 1e-9
    ]

    if len(tied_indices) > 1:
        tied_names = " | ".join(candidate_names[index] for index in tied_indices)
        status = f"Đồng điểm, lấy tên đầu: {tied_names}"
    else:
        status = "Đã lấy ứng viên gần nhất trong phiếu"

    return {
        "name": candidate_names[best_index],
        "similarity": best_score,
        "status": status,
    }


def apply_x_rules(agree, disagree):
    if agree is not None and disagree is None:
        return agree["label"], None, "single_agree_col"

    if agree is None or disagree is None:
        return (
            agree["label"] if agree else None,
            disagree["label"] if disagree else None,
            "missing_or_no_x_cells",
        )

    a = agree["label"]
    d = disagree["label"]

    if a == d == "x_mark":
        p_agree = agree["probs"]["x_mark"]
        p_disagree = disagree["probs"]["x_mark"]

        if p_agree > p_disagree:
            return (
                "x_mark",
                "x_cancelled",
                "both_x_keep_agree",
            )

        if p_disagree > p_agree:
            return (
                "x_cancelled",
                "x_mark",
                "both_x_keep_disagree",
            )

        return a, d, "both_x_equal_check"

    if a == "blank" and d == "x_cancelled":
        return a, "x_mark", "blank_cancel_to_x"

    if a == "x_cancelled" and d == "blank":
        return "x_mark", d, "cancel_blank_to_x"

    return a, d, "unchanged"


def summarize_x(agree_label, disagree_label):
    if agree_label is None and disagree_label is None:
        return "Không có ô X"

    if agree_label is not None and disagree_label is None:
        if agree_label == "x_mark":
            return "Đồng ý"
        if agree_label in {"blank", "x_cancelled"}:
            return "Không đồng ý"
        return str(agree_label)

    if agree_label is None or disagree_label is None:
        return "Thiếu ô để kiểm tra"

    if agree_label == "blank" and disagree_label == "blank":
        return "Không đồng ý"

    has_agree = agree_label == "x_mark"
    has_disagree = disagree_label == "x_mark"

    if has_agree and has_disagree:
        return "X ở cả hai ô — cần kiểm tra"

    if has_agree:
        return "Đồng ý"

    if has_disagree:
        return "Không đồng ý"

    return "Không có X hợp lệ"


def get_final_predict(row):
    if row["x_khong_dong_y"] == "Không có ô" and row["x_dong_y"] != "Không có ô":
        label = row["x_dong_y"]
        if label == "x_mark":
            return "agree"
        if label in {"blank", "x_cancelled"}:
            return "disagree"
        return ""

    if row["x_dong_y"] == "blank" and row["x_khong_dong_y"] == "blank":
        return "disagree"

    agree = row["x_dong_y"] == "x_mark"
    disagree = row["x_khong_dong_y"] == "x_mark"

    if agree and not disagree:
        return "agree"

    if disagree and not agree:
        return "disagree"

    return ""


# ============================================================
# 5. ĐỌC MANIFEST TỪ THƯ MỤC ĐÃ CROP
# ============================================================

def collect_cells_from_manifests(data_root):
    manifest_paths = sorted(data_root.rglob("manifest.json"))

    if not manifest_paths:
        raise FileNotFoundError(
            f"Không tìm thấy manifest.json trong {data_root}"
        )

    root_resolved = data_root.resolve()

    cells = []
    seen_keys = set()
    seen_files = set()

    for manifest_path in manifest_paths:
        ballot_dir = manifest_path.parent.resolve()
        ballot_id = ballot_dir.relative_to(root_resolved).as_posix()

        if ballot_id == ".":
            ballot_id = ballot_dir.name

        manifest = json.loads(
            manifest_path.read_text(encoding="utf-8-sig")
        )

        columns = int(manifest["columns"])

        if columns == 4:
            expected_columns = {
                "names": 1,
                "agree": 2,
                "disagree": 3,
            }
        elif columns == 3:
            expected_columns = {
                "names": 1,
                "agree": 2,
            }
        elif columns == 1:
            expected_columns = {"names": 0}
        else:
            raise ValueError(f"{ballot_id}: không hỗ trợ {columns} cột.")

        ballot_cells = []

        for cell in manifest["cells"]:
            category = cell["category"]

            if category == "index":
                continue

            if category not in expected_columns:
                raise ValueError(
                    f"{ballot_id}: category không hợp lệ: {category}"
                )

            row = int(cell["row"])
            column = int(cell["column"])

            if column != expected_columns[category]:
                raise ValueError(
                    f"{ballot_id}, hàng {row}: "
                    f"category={category} không khớp column={column}."
                )

            relative_file = str(cell["file"]).replace("\\", "/")
            image_path = (ballot_dir / relative_file).resolve()

            if not image_path.is_relative_to(ballot_dir):
                raise ValueError(f"Đường dẫn không hợp lệ: {relative_file}")

            if not image_path.is_file():
                raise FileNotFoundError(image_path)

            key = (ballot_id, row, category)

            if key in seen_keys or image_path in seen_files:
                raise ValueError(f"Crop bị trùng: {key}")

            seen_keys.add(key)
            seen_files.add(image_path)

            ballot_cells.append({
                "ballot_id": ballot_id,
                "row": row,
                "column": column,
                "category": category,
                "path": image_path,
                "file": image_path.relative_to(root_resolved).as_posix(),
            })

        expected_rows = set(range(1, int(manifest["data_rows"]) + 1))

        for category in expected_columns:
            actual_rows = {
                cell["row"]
                for cell in ballot_cells
                if cell["category"] == category
            }

            if actual_rows != expected_rows:
                raise ValueError(
                    f"{ballot_id}: số hàng của {category} "
                    "không khớp manifest."
                )

        cells.extend(ballot_cells)

    cells.sort(
        key=lambda cell: (
            cell["ballot_id"],
            cell["row"],
            cell["column"],
        )
    )

    name_cells = [
        cell for cell in cells
        if cell["category"] == "names"
    ]

    mark_cells = [
        cell for cell in cells
        if cell["category"] in {"agree", "disagree"}
    ]

    if not name_cells:
        raise ValueError("Không có ảnh ô tên.")

    print("Số phiếu:", len(manifest_paths))
    print("Số ô tên:", len(name_cells))
    print("Số ô Agree/Disagree:", len(mark_cells))

    return name_cells, mark_cells


# ============================================================
# 6. TỔNG HỢP KẾT QUẢ VÀ XUẤT CSV
# ============================================================

def build_export_dataframe(
    name_cells,
    strike_predictions,
    x_predictions,
    ocr_predictions,
    candidate_store,
    use_strike_override=False,
):
    results = []

    for cell in name_cells:
        ballot_id = cell["ballot_id"]
        row = cell["row"]
        key = cell_key(cell)

        strike_info = strike_predictions[key]
        raw_text = ocr_predictions[key]

        cand_names, cand_norm = get_candidates_for_ballot(ballot_id, candidate_store)
        name_result = match_candidate(raw_text, cand_names, cand_norm)

        strike_raw = strike_info["label"]
        strike_final = strike_raw
        name_status = name_result["status"]

        if (
            use_strike_override
            and strike_raw == "strike"
            and name_result["similarity"] is not None
            and name_result["similarity"] > STRIKE_OVERRIDE_SIMILARITY
        ):
            strike_final = "normal"
            name_status += (
                f" (Đổi Gach_Ten -> Ten do giống > {STRIKE_OVERRIDE_SIMILARITY:g}%)"
            )

        agree_info = x_predictions.get((ballot_id, row, "agree"))
        disagree_info = x_predictions.get((ballot_id, row, "disagree"))
        agree_final, disagree_final, rule = apply_x_rules(agree_info, disagree_info)

        result = {
            "phieu": ballot_id,
            "hang": row,
            "file": cell["file"],
            "ocr_raw": raw_text,
            "ten_doan": name_result["name"],
            "do_giong_ten_pct": (
                round(name_result["similarity"], 4)
                if name_result["similarity"] is not None
                else None
            ),
            "xu_ly_ten": name_status,
            "strike_raw": STRIKE_DISPLAY[strike_raw],
            "strike": STRIKE_DISPLAY[strike_final],
            "strike_softmax_pct": round(100 * strike_info["confidence"], 4),
            "x_dong_y_raw": agree_info["label"] if agree_info else "Không có ô",
            "x_khong_dong_y_raw": disagree_info["label"] if disagree_info else "Không có ô",
            "x_dong_y": agree_final if agree_final is not None else "Không có ô",
            "x_khong_dong_y": disagree_final if disagree_final is not None else "Không có ô",
            "quy_tac_x": RULE_DESCRIPTION[rule],
            "x_mark": summarize_x(agree_final, disagree_final),
        }

        for prefix, info in (("dong_y", agree_info), ("khong_dong_y", disagree_info)):
            for class_name in ("blank", "x_cancelled", "x_mark"):
                result[f"{prefix}_p_{class_name}_pct"] = (
                    round(100 * info["probs"][class_name], 4)
                    if info is not None
                    else None
                )

        results.append(result)

    result_df = pd.DataFrame(results).sort_values(["phieu", "hang"]).reset_index(drop=True)
    result_df["final_predict"] = result_df.apply(get_final_predict, axis=1)

    export_df = result_df[[
        "phieu",
        "hang",
        "ocr_raw",
        "ten_doan",
        "strike",
        "x_dong_y_raw",
        "x_khong_dong_y_raw",
        "final_predict",
    ]].copy()

    return export_df


def fix_row_numbering(df):
    fixed_df = df.copy()
    fixed_df["phieu"] = fixed_df["phieu"].astype(str)
    phieu_dau = fixed_df["phieu"].str.split(".").str[0]
    fixed_df["hang"] = fixed_df.groupby(phieu_dau, sort=False).cumcount() + 1
    return fixed_df


# ============================================================
# 7. ĐO ĐỘ PHỨC TẠP MÔ HÌNH (PARAMS, MACs, FLOPs) & SYNC CUDA
# ============================================================

def sync_cuda(device):
    if isinstance(device, torch.device) and device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def profile_single_forward(fn_forward):
    """
    Đo FLOPs và MACs cho 1 lần forward bằng torch.utils.flop_counter.FlopCounterMode.
    Quy ước chuẩn: 1 MAC = 2 FLOPs (nhân + cộng).
    """
    try:
        from torch.utils.flop_counter import FlopCounterMode
    except ImportError:
        return None, None

    with FlopCounterMode(display=False) as flop_counter:
        fn_forward()

    total_flops = int(flop_counter.get_total_flops())
    total_macs = total_flops // 2
    return total_macs, total_flops


def count_trainable_params(module):
    return sum(p.numel() for p in module.parameters())


def format_count(num):
    if num is None:
        return "N/A"
    if num >= 1e9:
        return f"{num / 1e9:.3f} G"
    if num >= 1e6:
        return f"{num / 1e6:.3f} M"
    if num >= 1e3:
        return f"{num / 1e3:.3f} K"
    return str(num)


def measure_models_complexity(
    strike_model,
    x_model,
    image_size,
    ocr_obj,
    device,
    backbone_label="ConvNeXt",
):
    """
    Đo Params, MACs, FLOPs cho 1 ảnh đầu vào (batch_size = 1) của từng mô hình độc lập.
    """
    strike_model.eval()
    x_model.eval()
    ocr_obj.model.eval()

    # 1. ConvNeXt độc lập - Strike
    h_s, w_s = image_size["strike"]
    dummy_strike = torch.randn(1, 3, h_s, w_s, device=device)
    macs_strike, flops_strike = profile_single_forward(
        lambda: strike_model(dummy_strike)
    )
    params_strike = count_trainable_params(strike_model)

    # 2. ConvNeXt độc lập - X mark
    h_x, w_x = image_size["x"]
    dummy_x = torch.randn(1, 3, h_x, w_x, device=device)
    macs_x, flops_x = profile_single_forward(
        lambda: x_model(dummy_x)
    )
    params_x = count_trainable_params(x_model)

    # 3. VietNameOCR
    dummy_ocr = torch.randn(1, 3, int(ocr_obj.img_height), int(ocr_obj.img_width), device=device)
    macs_ocr, flops_ocr = profile_single_forward(
        lambda: ocr_obj.model(dummy_ocr)
    )
    params_ocr = count_trainable_params(ocr_obj.model)

    total_params = params_strike + params_x + params_ocr

    rows = [
        {
            "Mô hình / Nhánh": f"{backbone_label} (Strike)",
            "Input (C×H×W)": f"3×{h_s}×{w_s}",
            "Params": format_count(params_strike),
            "MACs / ảnh": format_count(macs_strike),
            "FLOPs / ảnh": format_count(flops_strike),
            "_macs_raw": macs_strike,
            "_flops_raw": flops_strike,
        },
        {
            "Mô hình / Nhánh": f"{backbone_label} (X mark)",
            "Input (C×H×W)": f"3×{h_x}×{w_x}",
            "Params": format_count(params_x),
            "MACs / ảnh": format_count(macs_x),
            "FLOPs / ảnh": format_count(flops_x),
            "_macs_raw": macs_x,
            "_flops_raw": flops_x,
        },
        {
            "Mô hình / Nhánh": "OCR (VietNameOCR)",
            "Input (C×H×W)": f"3×{ocr_obj.img_height}×{ocr_obj.img_width}",
            "Params": format_count(params_ocr),
            "MACs / ảnh": format_count(macs_ocr),
            "FLOPs / ảnh": format_count(flops_ocr),
            "_macs_raw": macs_ocr,
            "_flops_raw": flops_ocr,
        },
    ]

    # Tổng theo 1 hàng phiếu chuẩn (1 ô tên qua Strike + 1 ô tên qua OCR + 2 ô Agree/Disagree qua X)
    if all(r["_macs_raw"] is not None for r in rows):
        row_macs = macs_strike + macs_ocr + 2 * macs_x
        row_flops = flops_strike + flops_ocr + 2 * flops_x
    else:
        row_macs, row_flops = None, None

    rows.append({
        "Mô hình / Nhánh": "TỔNG / 1 HÀNG PHIẾU (1 Tên + 2 Ô X)",
        "Input (C×H×W)": "-",
        "Params": format_count(total_params),
        "MACs / ảnh": format_count(row_macs),
        "FLOPs / ảnh": format_count(row_flops),
        "_macs_raw": row_macs,
        "_flops_raw": row_flops,
    })

    return rows


# ============================================================
# 8. ĐÁNH GIÁ KẾT QUẢ VỚI GROUND TRUTH (CER/WER, F1, TIMING)
# ============================================================

def norm_text(text):
    if pd.isna(text):
        return ""
    text = unicodedata.normalize("NFC", str(text))
    return " ".join(text.strip().split())


def norm_strike(val):
    s = norm_text(val).casefold()
    if s in {"gach_ten", "gạch tên", "strike", "1", "true", "yes"}:
        return "Gach_Ten"
    if s in {"ten", "tên", "normal", "0", "false", "no"}:
        return "Ten"
    return norm_text(val)


def norm_vote(val):
    s = norm_text(val).casefold()
    if s in {"agree", "dong_y", "đồng ý", "1"}:
        return "agree"
    if s in {"disagree", "khong_dong_y", "không đồng ý", "0", "-1"}:
        return "disagree"
    if s in {"cancelled", "x_cancelled", "huy", "hủy", "gach", "gạch"}:
        return "cancelled"
    if s in {"", "none", "null", "nan", "blank", "khong_x", "không có x"}:
        return ""
    return s


def edit_distance(seq_a, seq_b):
    prev = list(range(len(seq_b) + 1))
    for i, a in enumerate(seq_a, start=1):
        curr = [i]
        for j, b in enumerate(seq_b, start=1):
            curr.append(min(
                curr[-1] + 1,
                prev[j] + 1,
                prev[j - 1] + (a != b),
            ))
        prev = curr
    return prev[-1]


def compute_cer_wer(gt_list, pred_list, exempt_mask=None, ignore_case=False):
    gt_list = list(gt_list)
    pred_list = list(pred_list)
    if exempt_mask is None:
        exempt_list = [False] * len(gt_list)
    else:
        exempt_list = [bool(x) for x in exempt_mask]

    total_char_edits, total_gt_chars = 0, 0
    total_word_edits, total_gt_words = 0, 0
    exact_matches = 0

    for gt, pred, is_exempt in zip(gt_list, pred_list, exempt_list):
        g = norm_text(gt)
        if ignore_case:
            g = g.casefold()

        g_words = g.split()
        total_gt_chars += max(len(g), 1)
        total_gt_words += max(len(g_words), 1)

        # Nếu đoán Gach_Ten -> miễn xét lỗi OCR, tính đúng trọn vẹn trong tổng mẫu
        if is_exempt:
            exact_matches += 1
            continue

        p = norm_text(pred)
        if ignore_case:
            p = p.casefold()

        if g == p:
            exact_matches += 1

        total_char_edits += edit_distance(list(g), list(p))
        total_word_edits += edit_distance(g_words, p.split())

    n = max(len(gt_list), 1)
    return {
        "Số mẫu": len(gt_list),
        "CER (%)": round(100.0 * total_char_edits / max(total_gt_chars, 1), 4),
        "WER (%)": round(100.0 * total_word_edits / max(total_gt_words, 1), 4),
        "Exact Match (%)": round(100.0 * exact_matches / n, 4),
        "Exact / Total": f"{exact_matches}/{len(gt_list)}",
        "Char Edits / Total": f"{total_char_edits}/{total_gt_chars}",
        "Word Edits / Total": f"{total_word_edits}/{total_gt_words}",
    }


def compute_classification_metrics(y_true, y_pred, labels=None):
    y_true = list(y_true)
    y_pred = list(y_pred)
    if labels is None:
        labels = sorted(set(y_true) | set(y_pred))

    rows = []
    total_tp = 0
    total_samples = len(y_true)

    for lbl in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p == lbl)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != lbl and p == lbl)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p != lbl)
        support = tp + fn

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        total_tp += tp
        rows.append({
            "Class": lbl if lbl != "" else "<empty>",
            "Precision (%)": round(100.0 * precision, 2),
            "Recall (%)": round(100.0 * recall, 2),
            "F1 (%)": round(100.0 * f1, 2),
            "Support": support,
        })

    df_cls = pd.DataFrame(rows)
    valid_df = df_cls[df_cls["Support"] > 0]

    macro_p = valid_df["Precision (%)"].mean() if len(valid_df) else 0.0
    macro_r = valid_df["Recall (%)"].mean() if len(valid_df) else 0.0
    macro_f1 = valid_df["F1 (%)"].mean() if len(valid_df) else 0.0

    weights = valid_df["Support"] / max(valid_df["Support"].sum(), 1)
    weighted_p = (valid_df["Precision (%)"] * weights).sum() if len(valid_df) else 0.0
    weighted_r = (valid_df["Recall (%)"] * weights).sum() if len(valid_df) else 0.0
    weighted_f1 = (valid_df["F1 (%)"] * weights).sum() if len(valid_df) else 0.0
    accuracy = 100.0 * total_tp / max(total_samples, 1)

    summary_rows = pd.DataFrame([
        {
            "Class": "Macro Avg",
            "Precision (%)": round(macro_p, 2),
            "Recall (%)": round(macro_r, 2),
            "F1 (%)": round(macro_f1, 2),
            "Support": total_samples,
        },
        {
            "Class": "Weighted Avg",
            "Precision (%)": round(weighted_p, 2),
            "Recall (%)": round(weighted_r, 2),
            "F1 (%)": round(weighted_f1, 2),
            "Support": total_samples,
        },
        {
            "Class": "Accuracy / Micro-F1",
            "Precision (%)": round(accuracy, 2),
            "Recall (%)": round(accuracy, 2),
            "F1 (%)": round(accuracy, 2),
            "Support": total_samples,
        },
    ])

    return pd.concat([df_cls, summary_rows], ignore_index=True)


def read_xlsx_fallback(xlsx_path):
    """Đọc sheet đầu tiên của file .xlsx bằng thư viện chuẩn khi chưa cài openpyxl."""
    with zipfile.ZipFile(xlsx_path, "r") as zf:
        names = zf.namelist()
        shared_strings = []
        if "xl/sharedStrings.xml" in names:
            ss_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in ss_root:
                if si.tag.endswith("}si") or si.tag == "si":
                    shared_strings.append(
                        "".join(
                            t.text or ""
                            for t in si.iter()
                            if t.tag.endswith("}t") or t.tag == "t"
                        )
                    )

        sheet_name = "xl/worksheets/sheet1.xml"
        if sheet_name not in names:
            sheet_candidates = sorted(
                n for n in names if n.startswith("xl/worksheets/sheet") and n.endswith(".xml")
            )
            if not sheet_candidates:
                raise ValueError(f"Không tìm thấy worksheet trong {xlsx_path}")
            sheet_name = sheet_candidates[0]

        sheet_root = ET.fromstring(zf.read(sheet_name))
        rows_dict_list = []
        max_col = -1

        for row_el in sheet_root.iter():
            if not (row_el.tag.endswith("}row") or row_el.tag == "row"):
                continue
            row_map = {}
            next_col = 0
            for cell_el in row_el:
                if not (cell_el.tag.endswith("}c") or cell_el.tag == "c"):
                    continue
                ref = cell_el.attrib.get("r", "")
                letters = "".join(ch for ch in ref if ch.isalpha()).upper()
                if letters:
                    col_idx = 0
                    for ch in letters:
                        col_idx = col_idx * 26 + (ord(ch) - ord("A") + 1)
                    col_idx -= 1
                else:
                    col_idx = next_col
                next_col = col_idx + 1

                cell_type = cell_el.attrib.get("t", "")
                if cell_type == "inlineStr":
                    val = "".join(
                        t.text or ""
                        for t in cell_el.iter()
                        if t.tag.endswith("}t") or t.tag == "t"
                    )
                else:
                    v_el = next(
                        (x for x in cell_el if x.tag.endswith("}v") or x.tag == "v"),
                        None,
                    )
                    raw_v = (v_el.text or "") if v_el is not None else ""
                    if cell_type == "s" and raw_v.strip().isdigit():
                        s_idx = int(raw_v.strip())
                        val = shared_strings[s_idx] if 0 <= s_idx < len(shared_strings) else raw_v
                    else:
                        val = raw_v

                row_map[col_idx] = val
                if col_idx > max_col:
                    max_col = col_idx

            if any(str(v).strip() for v in row_map.values()):
                rows_dict_list.append(row_map)

        if max_col < 0 or not rows_dict_list:
            return pd.DataFrame()

        matrix = [
            [row_map.get(c, None) for c in range(max_col + 1)]
            for row_map in rows_dict_list
        ]
        return pd.DataFrame(matrix, dtype=str)


def load_ground_truth_df(ground_truth_path):
    suffix = ground_truth_path.suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        try:
            gt_raw = pd.read_excel(ground_truth_path, header=None, dtype=str)
        except ImportError:
            if suffix == ".xlsx":
                gt_raw = read_xlsx_fallback(ground_truth_path)
            else:
                raise
    else:
        gt_raw = pd.read_csv(ground_truth_path, header=None, dtype=str, encoding="utf-8-sig")

    if gt_raw.shape[1] >= 5:
        gt_df = gt_raw.iloc[:, :5].copy()
        gt_df.columns = ["phieu", "hang", "gt_name", "gt_strike", "gt_final_predict"]
    elif gt_raw.shape[1] == 4:
        gt_df = gt_raw.iloc[:, :4].copy()
        col3_samples = {
            norm_strike(v)
            for v in gt_df.iloc[1:, 3].dropna()
            if str(v).strip()
        }
        if col3_samples & {"Ten", "Gach_Ten"}:
            gt_df.columns = ["phieu", "hang", "gt_name", "gt_strike"]
            gt_df["gt_final_predict"] = ""
        else:
            gt_df.columns = ["phieu", "hang", "gt_name", "gt_final_predict"]
            gt_df["gt_strike"] = "Ten"
    else:
        raise ValueError(
            f"File Ground Truth cần ít nhất 4 cột, nhưng chỉ có {gt_raw.shape[1]} cột."
        )

    gt_df = gt_df.dropna(subset=["phieu", "hang"]).copy()
    hang_num = pd.to_numeric(gt_df["hang"].astype(str).str.strip(), errors="coerce")
    gt_df = gt_df[hang_num.notna()].copy()
    gt_df["hang"] = hang_num[hang_num.notna()].astype(int)

    gt_df["phieu"] = gt_df["phieu"].astype(str).str.strip().str.replace(r"(?i)^img_", "", regex=True)
    gt_df["gt_name"] = gt_df["gt_name"].apply(norm_text)
    gt_df["gt_strike"] = gt_df["gt_strike"].apply(norm_strike)
    gt_df["gt_final_predict"] = gt_df["gt_final_predict"].apply(norm_vote)
    return gt_df


def evaluate_predictions(
    pred_path,
    ground_truth_path,
    output_dir,
    timing_dict=None,
    complexity_rows=None,
    backbone_label="ConvNeXt",
    error_prefix="error_analysis_convnext",
):
    ground_truth_path = Path(ground_truth_path)
    pred_path = Path(pred_path)
    output_dir = Path(output_dir)

    if not ground_truth_path.is_file():
        print(f"\n[Bỏ qua đánh giá] Không tìm thấy file Ground Truth: {ground_truth_path}")
        return None

    gt_df = load_ground_truth_df(ground_truth_path)

    pred_df = pd.read_csv(pred_path, dtype={"phieu": str})
    pred_df["phieu"] = pred_df["phieu"].str.strip().str.replace(r"(?i)^img_", "", regex=True)
    pred_df["hang"] = pred_df["hang"].astype(int)

    if (
        (gt_df.groupby("phieu")["hang"].min() > 1).any()
        and not (pred_df.groupby("phieu")["hang"].min() > 1).any()
    ):
        phieu_dau = pred_df["phieu"].str.split(".").str[0]
        pred_df["hang"] = pred_df.groupby(phieu_dau, sort=False).cumcount() + 1

    eval_df = pd.merge(gt_df, pred_df, on=["phieu", "hang"], how="inner")

    pred_strike = eval_df["strike"].apply(norm_strike)
    pred_vote = eval_df["final_predict"].apply(norm_vote)
    is_pred_strike = pred_strike == "Gach_Ten"

    n_total = len(eval_df)

    print("\n" + "=" * 95)
    print(f"ĐÁNH GIÁ TRÊN {n_total} MẪU (Ground Truth: {ground_truth_path.name} | Pred: {pred_path.name})")
    if n_total != len(gt_df) or n_total != len(pred_df):
        print(
            f"[CẢNH BÁO] Số dòng khớp ({n_total}) khác tổng số dòng "
            f"(Ground Truth: {len(gt_df)} | File dự đoán: {len(pred_df)}) — kiểm tra lại đúng cặp dữ liệu!"
        )
    print("=" * 95)

    # --- 1. CER & WER ---
    print(f"\n1. CHỈ SỐ NHẬN DẠNG TÊN (OCR - CER & WER TRÊN TOÀN BỘ {n_total} MẪU):")
    ocr_metrics_df = pd.DataFrame([
        {
            "Giai đoạn": "OCR thô (ocr_raw) - áp dụng quy tắc Gach_Ten",
            **compute_cer_wer(eval_df["gt_name"], eval_df["ocr_raw"], exempt_mask=is_pred_strike),
        },
        {
            "Giai đoạn": "Sau đối chiếu (ten_doan) - áp dụng quy tắc Gach_Ten",
            **compute_cer_wer(eval_df["gt_name"], eval_df["ten_doan"], exempt_mask=is_pred_strike),
        },
        {
            "Giai đoạn": "Sau đối chiếu (ten_doan) - không áp dụng quy tắc (tham khảo)",
            **compute_cer_wer(eval_df["gt_name"], eval_df["ten_doan"], exempt_mask=None),
        },
    ])
    print(ocr_metrics_df.to_string(index=False))

    # --- 2. STRIKE DETECTION ---
    print("\n2. CHỈ SỐ PHÁT HIỆN GẠCH TÊN (STRIKE - PRECISION / RECALL / F1):")
    strike_metrics_df = compute_classification_metrics(
        eval_df["gt_strike"],
        pred_strike,
        labels=["Gach_Ten", "Ten"],
    )
    print(strike_metrics_df.to_string(index=False))

    # --- 3. FINAL VOTE ---
    print("\n3. CHỈ SỐ KẾT QUẢ BẦU CHỌN (FINAL_PREDICT - PRECISION / RECALL / F1):")
    present_votes = set(eval_df["gt_final_predict"]) | set(pred_vote)
    if "disagree" in present_votes or "cancelled" not in present_votes:
        vote_labels = ["agree", "disagree"]
    else:
        vote_labels = ["agree", "cancelled"]
    if "" in present_votes:
        vote_labels.append("")
    for extra in sorted(present_votes):
        if extra not in vote_labels:
            vote_labels.append(extra)
    vote_metrics_df = compute_classification_metrics(
        eval_df["gt_final_predict"],
        pred_vote,
        labels=vote_labels,
    )
    print(vote_metrics_df.to_string(index=False))

    # --- 4. TỔNG HỢP THEO TỪNG TASK, TOÀN HÀNG & TOÀN PHIẾU ---
    t1_ok = is_pred_strike | (eval_df["gt_name"] == eval_df["ten_doan"].apply(norm_text))
    t2_ok = eval_df["gt_strike"] == pred_strike
    t3_ok = eval_df["gt_final_predict"] == pred_vote
    all_3_ok = t1_ok & t2_ok & t3_ok

    phieu_goc = eval_df["phieu"].str.split(".").str[0].str.strip()
    ballot_ok = all_3_ok.groupby(phieu_goc).all()
    n_ballots_ok = int(ballot_ok.sum())
    n_ballots_total = len(ballot_ok)

    print("\n4. TỔNG HỢP ĐỘ CHÍNH XÁC (QUY TẮC MIỄN XÉT TÊN KHI ĐOÁN Gach_Ten):")
    summary_task_df = pd.DataFrame([
        {
            "Hạng mục đánh giá": "Đúng hoàn toàn cả phiếu (toàn bộ dòng & cả 3 task)",
            "Số lượng đúng / Tổng": f"{n_ballots_ok} / {n_ballots_total} phiếu",
            "Tỷ lệ chính xác (%)": round(100.0 * n_ballots_ok / max(n_ballots_total, 1), 2),
        },
        {
            "Hạng mục đánh giá": "Đúng đồng thời cả 3 task theo dòng",
            "Số lượng đúng / Tổng": f"{all_3_ok.sum()} / {n_total} dòng",
            "Tỷ lệ chính xác (%)": round(100.0 * all_3_ok.mean(), 2),
        },
        {
            "Hạng mục đánh giá": "Task 1: Họ tên (ten_doan)",
            "Số lượng đúng / Tổng": f"{t1_ok.sum()} / {n_total} dòng",
            "Tỷ lệ chính xác (%)": round(100.0 * t1_ok.mean(), 2),
        },
        {
            "Hạng mục đánh giá": "Task 2: Gạch tên (strike)",
            "Số lượng đúng / Tổng": f"{t2_ok.sum()} / {n_total} dòng",
            "Tỷ lệ chính xác (%)": round(100.0 * t2_ok.mean(), 2),
        },
        {
            "Hạng mục đánh giá": "Task 3: Chốt dấu X (final_predict)",
            "Số lượng đúng / Tổng": f"{t3_ok.sum()} / {n_total} dòng",
            "Tỷ lệ chính xác (%)": round(100.0 * t3_ok.mean(), 2),
        },
    ])
    print(summary_task_df.to_string(index=False))

    error_df = eval_df[~all_3_ok].copy()
    failed_ballots = sorted(
        ballot_ok[~ballot_ok].index.tolist(),
        key=lambda x: int(x) if str(x).isdigit() else float("inf"),
    )

    rows_report = []
    for idx, r in error_df.iterrows():
        p_s = pred_strike.loc[idx]
        p_v = pred_vote.loc[idx]
        p_n = norm_text(r["ten_doan"])

        sai_tasks = []
        if p_s != "Gach_Ten" and p_n != r["gt_name"]:
            sai_tasks.append("Tên")
        if p_s != r["gt_strike"]:
            sai_tasks.append("Strike")
        if p_v != r["gt_final_predict"]:
            sai_tasks.append("Vote")

        phieu_str = str(r["phieu"]).strip()
        phieu_head = phieu_str.split(".")[0]
        phieu_num = int(phieu_head) if phieu_head.isdigit() else float("inf")

        rows_report.append({
            "_sort_phieu": phieu_num,
            "phieu_goc": phieu_head,
            "phieu": phieu_str,
            "hang": int(r["hang"]),
            "task_sai": " + ".join(sai_tasks),
            "gt_name": r["gt_name"],
            "ocr_raw": r["ocr_raw"],
            "ten_doan": p_n,
            "gt_strike": r["gt_strike"],
            "pred_strike": p_s,
            "gt_vote": r["gt_final_predict"],
            "pred_vote": p_v,
        })

    if rows_report:
        clean_error_df = (
            pd.DataFrame(rows_report)
            .sort_values(["_sort_phieu", "phieu", "hang"])
            .drop(columns=["_sort_phieu"])
            .reset_index(drop=True)
        )
        print(f"\nCác phiếu bị sai ít nhất 1 dòng ({len(failed_ballots)} phiếu): {failed_ballots}")
        print(clean_error_df.to_string(index=False))
    else:
        clean_error_df = pd.DataFrame(columns=[
            "phieu_goc", "phieu", "hang", "task_sai",
            "gt_name", "ocr_raw", "ten_doan",
            "gt_strike", "pred_strike", "gt_vote", "pred_vote",
        ])

    # --- 5. THỜI GIAN CHẠY ---
    if timing_dict:
        print("\n5. THỜI GIAN CHẠY PIPELINE:")
        n_rows = max(n_total, 1)
        n_sheets = max(eval_df["phieu"].nunique(), 1)

        t_crop = timing_dict.get("crop_sec", 0.0)
        t_strike = timing_dict.get("strike_sec", timing_dict.get("convnext_strike_sec", 0.0))
        t_x = timing_dict.get("x_sec", timing_dict.get("convnext_x_sec", 0.0))
        t_ocr = timing_dict.get("ocr_sec", 0.0)
        t_post = timing_dict.get("postprocess_sec", 0.0)
        t_all = timing_dict.get("total_pipeline_sec", 0.0)

        if t_all <= 0:
            t_all = t_crop + t_strike + t_x + t_ocr + t_post

        timing_rows = []
        if t_crop > 0:
            timing_rows.append({
                "Bước xử lý": "Crop & nắn bảng (crop_img)",
                "Tổng thời gian (s)": round(t_crop, 3),
                "Trung bình / hàng (ms)": round(1000 * t_crop / n_rows, 2),
            })
        timing_rows.extend([
            {
                "Bước xử lý": f"{backbone_label} (Strike)",
                "Tổng thời gian (s)": round(t_strike, 3),
                "Trung bình / hàng (ms)": round(1000 * t_strike / n_rows, 2),
            },
            {
                "Bước xử lý": f"{backbone_label} (X mark)",
                "Tổng thời gian (s)": round(t_x, 3),
                "Trung bình / hàng (ms)": round(1000 * t_x / n_rows, 2),
            },
            {
                "Bước xử lý": "OCR (VietNameOCR)",
                "Tổng thời gian (s)": round(t_ocr, 3),
                "Trung bình / hàng (ms)": round(1000 * t_ocr / n_rows, 2),
            },
            {
                "Bước xử lý": "Hậu xử lý & đối chiếu tên",
                "Tổng thời gian (s)": round(t_post, 3),
                "Trung bình / hàng (ms)": round(1000 * t_post / n_rows, 2),
            },
            {
                "Bước xử lý": "TỔNG CỘNG PIPELINE",
                "Tổng thời gian (s)": round(t_all, 3),
                "Trung bình / hàng (ms)": round(1000 * t_all / n_rows, 2),
            },
        ])
        timing_df = pd.DataFrame(timing_rows)
        print(timing_df.to_string(index=False))
        print(
            f"\nTốc độ trung bình mỗi tờ phiếu ({n_sheets} tờ): {t_all / n_sheets:.3f} s/tờ "
            f"| Mỗi bộ phiếu ({n_ballots_total} phiếu): {t_all / max(n_ballots_total, 1):.3f} s/phiếu"
        )

    # --- 6. ĐỘ PHỨC TẠP MÔ HÌNH (PARAMS, MACs, FLOPs) ---
    if complexity_rows:
        print("\n6. ĐỘ PHỨC TẠP MÔ HÌNH (PARAMS, MACs, FLOPs):")
        comp_df = pd.DataFrame(complexity_rows).drop(columns=["_macs_raw", "_flops_raw"])
        print(comp_df.to_string(index=False))

        n_name_cells = len(eval_df)
        n_mark_cells = int(eval_df["x_dong_y_raw"].isin(["blank", "x_cancelled", "x_mark"]).sum()) + int(
            eval_df["x_khong_dong_y_raw"].isin(["blank", "x_cancelled", "x_mark"]).sum()
        )
        m_strike = complexity_rows[0]["_macs_raw"]
        m_x = complexity_rows[1]["_macs_raw"]
        m_ocr = complexity_rows[2]["_macs_raw"]
        if m_strike is not None and m_x is not None and m_ocr is not None:
            dataset_macs = n_name_cells * (m_strike + m_ocr) + n_mark_cells * m_x
            dataset_flops = 2 * dataset_macs
            print(
                f"\nTổng chi phí tính toán toàn tập ({n_name_cells} ô tên, {n_mark_cells} ô X): "
                f"{format_count(dataset_macs)}MACs | {format_count(dataset_flops)}FLOPs"
            )

    # --- 7. XUẤT FILE CÁC DÒNG SAI ---
    error_out = output_dir / f"{error_prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.csv"
    clean_error_df.to_csv(error_out, index=False, encoding="utf-8-sig")
    print(f"\nĐã lưu {len(clean_error_df)} hàng dự đoán sai tại: {error_out}")

    return error_out


# ============================================================
# 9. HÀM HỖ TRỢ LOAD CHECKPOINT CONVNEXT ĐỘC LẬP
# ============================================================

def load_independent_convnext(checkpoint_path, expected_task, expected_classes, device):
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    if not {"model_state_dict", "config"}.issubset(checkpoint):
        raise ValueError(
            f"Checkpoint {checkpoint_path} phải chứa "
            "model_state_dict và config."
        )

    ckpt_task = checkpoint.get("task")
    if ckpt_task is not None and ckpt_task != expected_task:
        raise ValueError(
            f"Checkpoint {checkpoint_path} thuộc task '{ckpt_task}', "
            f"nhưng đang load cho '{expected_task}'."
        )

    cfg = checkpoint["config"]
    backbone_name = cfg.get("backbone", "convnext_small")
    dropout = float(cfg.get("dropout", 0.2))

    raw_mapping = cfg["class_to_idx"][expected_task]
    mapping = {name: int(index) for name, index in raw_mapping.items()}

    if (
        set(mapping) != expected_classes
        or set(mapping.values()) != set(range(len(expected_classes)))
    ):
        raise ValueError(f"Mapping không hợp lệ cho {expected_task}: {mapping}")

    idx_to_class = {index: name for name, index in mapping.items()}
    target_size = tuple(int(value) for value in cfg["image_size"][expected_task])
    mean = cfg["mean"]
    std = cfg["std"]

    model = IndependentConvNeXt(
        num_classes=len(expected_classes),
        backbone_name=backbone_name,
        dropout=dropout,
    )
    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )
    model = model.to(device).eval()

    meta = {
        "backbone_name": backbone_name,
        "epoch": checkpoint.get("epoch"),
        "class_to_idx": mapping,
        "idx_to_class": idx_to_class,
        "target_size": target_size,
        "mean": mean,
        "std": std,
    }
    del checkpoint
    return model, meta


# ============================================================
# 10. CHẠY TOÀN BỘ PIPELINE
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

    device = torch.device(
        "cuda:0" if torch.cuda.is_available() else "cpu"
    )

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

    # 1. Load OCR fine-tune (predict.py ở BASE_DIR, package model/ ở VietNameOCR)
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

    # 2. Load 2 mô hình ConvNeXt độc lập (Strike & X)
    strike_model, strike_meta = load_independent_convnext(
        checkpoint_path=strike_checkpoint_path,
        expected_task="strike",
        expected_classes={"strike", "normal"},
        device=device,
    )
    x_model, x_meta = load_independent_convnext(
        checkpoint_path=x_checkpoint_path,
        expected_task="x",
        expected_classes={"blank", "x_cancelled", "x_mark"},
        device=device,
    )

    backbone_label = (
        strike_meta["backbone_name"]
        if strike_meta["backbone_name"] == x_meta["backbone_name"]
        else f"{strike_meta['backbone_name']}/{x_meta['backbone_name']}"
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

    print(f"Đã load {backbone_label} (Strike) & {backbone_label} (X).")
    print("Best epoch (Strike / X):", strike_meta["epoch"], "/", x_meta["epoch"])
    print("Mapping:", class_to_idx)
    print("Input H × W:", image_size)
    print("Device:", next(strike_model.parameters()).device)

    # Đo độ phức tạp mô hình (Params, MACs, FLOPs) trước khi bấm giờ inference
    complexity_rows = measure_models_complexity(
        strike_model=strike_model,
        x_model=x_model,
        image_size=image_size,
        ocr_obj=ocr,
        device=device,
        backbone_label=backbone_label,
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

    # 4. Predict X, Strike và OCR (có đồng bộ CUDA để đo thời gian chuẩn)
    sync_cuda(device)
    t0 = time.perf_counter()
    x_predictions = predict_convnext(
        model=x_model,
        cell_list=mark_cells,
        task="x",
        idx_to_class=idx_to_class,
        image_size=image_size,
        normalize_tensor=normalize_x,
        backbone_label=backbone_label,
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
        backbone_label=backbone_label,
        batch_size=batch_size,
        print_each_cell=print_each_cell,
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

    # 5. Đối chiếu tên ứng viên & áp dụng quy tắc xuất CSV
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
        "predictions_convnext_"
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
        "convnext_strike_sec": t_strike,
        "convnext_x_sec": t_x,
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

    # In bảng độ phức tạp mô hình ngay cả khi chưa có file Ground Truth
    print("\n========== ĐỘ PHỨC TẠP MÔ HÌNH ==========")
    print(pd.DataFrame(complexity_rows).drop(columns=["_macs_raw", "_flops_raw"]).to_string(index=False))

    # 6. Đánh giá với Ground Truth (nếu có file ground truth)
    if ground_truth_path is not None:
        evaluate_predictions(
            pred_path=out_path_fixed,
            ground_truth_path=ground_truth_path,
            output_dir=output_dir,
            timing_dict=timing_dict,
            complexity_rows=complexity_rows,
            backbone_label=backbone_label,
        )
    return out_path_fixed


def main():
    parser = argparse.ArgumentParser(
        description="Pipeline dự đoán OCR, Strike, X (ConvNeXt độc lập), xuất CSV và đánh giá trên VS Code."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help="Thư mục chứa ảnh phiếu gốc đầu vào",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help="Thư mục chứa ảnh đã crop và manifest.json",
    )
    parser.add_argument(
        "--ocr-source-root",
        type=Path,
        default=DEFAULT_OCR_SOURCE_ROOT,
        help="Thư mục chứa package model/ của VietNameOCR",
    )
    parser.add_argument(
        "--ocr-config",
        type=Path,
        default=DEFAULT_OCR_CONFIG_PATH,
        help="Đường dẫn file YAML cấu hình OCR",
    )
    parser.add_argument(
        "--ocr-weights",
        type=Path,
        default=DEFAULT_OCR_WEIGHTS_PATH,
        help="Đường dẫn file weights OCR (.pth)",
    )
    parser.add_argument(
        "--strike-checkpoint",
        type=Path,
        default=DEFAULT_STRIKE_CHECKPOINT_PATH,
        help="Đường dẫn checkpoint ConvNeXt cho task Strike (.pt)",
    )
    parser.add_argument(
        "--x-checkpoint",
        type=Path,
        default=DEFAULT_X_CHECKPOINT_PATH,
        help="Đường dẫn checkpoint ConvNeXt cho task X (.pt)",
    )
    parser.add_argument(
        "--candidate-path",
        type=Path,
        default=DEFAULT_CANDIDATE_PATH,
        help="Đường dẫn file candidate.txt (tùy chọn)",
    )
    parser.add_argument(
        "--ground-truth",
        type=Path,
        default=DEFAULT_GROUND_TRUTH_PATH,
        help="Đường dẫn file Ground Truth (.csv hoặc .xlsx)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Thư mục lưu file CSV kết quả và error_analysis.csv",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
        help="Batch size cho ConvNeXt (mặc định: 32)",
    )
    parser.add_argument(
        "--no-print-each-cell",
        action="store_true",
        help="Tắt in chi tiết xác suất từng ô",
    )
    parser.add_argument(
        "--eval-pred",
        type=Path,
        default=None,
        help="Chỉ chạy đánh giá trên file predictions_convnext_*_fixed.csv đã có sẵn (không chạy lại model)",
    )
    args = parser.parse_args()

    if args.eval_pred is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        evaluate_predictions(
            pred_path=args.eval_pred,
            ground_truth_path=args.ground_truth,
            output_dir=args.output_dir,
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
    )


if __name__ == "__main__":
    main()