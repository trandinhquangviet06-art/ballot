import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.crop_img import (
    HEADER_ROWS,
    detect_header_rows,
    find_table,
    process,
    read_image,
)


def _synthetic_page(with_title: bool, tilt_px: int = 0, tight_crop: bool = False):
    img = np.full((1200, 900, 3), 240, dtype=np.uint8)
    # Nền bàn tối phía trên mép giấy (y < 70) để kiểm tra không dính mặt bàn
    img[:70, :] = 35
    top_y = 260 if with_title else 135
    if with_title:
        cv2.putText(
            img,
            "NHIEM KY 2026-2028",
            (310, top_y - 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (20, 20, 20),
            2,
        )
    corners = np.float32([
        [250, top_y - tilt_px],
        [650, top_y + tilt_px],
        [650, top_y + 300 + tilt_px],
        [250, top_y + 300 - tilt_px],
    ])
    ys = [0, 60, 120, 180, 240, 300]
    if tight_crop:
        y0 = max(0, int(corners[:, 1].min()))
        img = img[y0:, :]
        corners[:, 1] -= y0
    return img, corners, ys


def test_default_header_rows_is_none():
    assert HEADER_ROWS is None, f"Expected HEADER_ROWS is None, got {HEADER_ROWS!r}"


def test_detect_header_rows_synthetic_cases():
    img_h, c_h, ys = _synthetic_page(with_title=True, tilt_px=12)
    assert detect_header_rows(img_h, c_h, ys, columns=1) == 1

    img_no, c_no, ys = _synthetic_page(with_title=False, tilt_px=12)
    assert detect_header_rows(img_no, c_no, ys, columns=1) == 0
    assert detect_header_rows(img_no, c_no, ys, columns=4) == 0

    # Bảng chỉ có 1 hàng -> luôn trả 0
    assert detect_header_rows(img_h, c_h, [0, 60], columns=1) == 0

    # Ảnh cắt cụt sát mép đỉnh bảng -> fallback theo số cột
    img_tight, c_tight, ys = _synthetic_page(with_title=True, tight_crop=True)
    assert detect_header_rows(img_tight, c_tight, ys, columns=1) == 0
    assert detect_header_rows(img_tight, c_tight, ys, columns=4) == 1


def test_rotated_low_title_and_keystone():
    # Vẽ trang lớn có chữ tiêu đề sát mép trên bảng (top_y - 15), sau đó xoay cả ảnh & corners 10 độ
    img = np.full((1600, 1400, 3), 240, dtype=np.uint8)
    top_y = 420
    cv2.putText(
        img,
        "NHIEM KY 2026-2028",
        (520, top_y - 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (20, 20, 20),
        2,
    )
    # Keystone: đáy bảng rộng hơn đỉnh bảng
    corners = np.float32([
        [450, top_y],
        [950, top_y],
        [1040, top_y + 480],
        [360, top_y + 480],
    ])
    ys = [0, 80, 160, 240, 320, 400, 480]

    mat = cv2.getRotationMatrix2D((700, 700), 10.0, 1.0)
    rot_img = cv2.warpAffine(img, mat, (1400, 1600), borderValue=(35, 35, 35))
    ones = np.ones((4, 1), dtype=np.float32)
    rot_corners = (mat @ np.hstack([corners, ones]).T).T.astype(np.float32)

    assert detect_header_rows(rot_img, rot_corners, ys, columns=1) == 1


def test_light_desk_narrow_margin_and_oob_corners():
    ys = [0, 60, 120, 180, 240, 300]

    # 1. Mặt bàn màu sáng (190 và 215 so với giấy 240) trên phiếu 4 cột không tiêu đề -> phải trả 0
    for desk_val in (190, 215):
        img = np.full((1200, 900, 3), 240, dtype=np.uint8)
        img[:95, :] = desk_val
        corners = np.float32([[200, 135], [700, 135], [700, 435], [200, 435]])
        assert detect_header_rows(img, corners, ys, columns=4) == 0, f"Failed for desk_val={desk_val}"

    # 2. Lề giấy trắng phía trên bảng rất hẹp (< 18px) dưới nền bàn tối trên phiếu 4 cột -> không đủ chỗ cho tiêu đề -> 0
    img_narrow = np.full((1200, 900, 3), 240, dtype=np.uint8)
    img_narrow[:120, :] = 30
    c_narrow = np.float32([[200, 135], [700, 135], [700, 435], [200, 435]])
    assert detect_header_rows(img_narrow, c_narrow, ys, columns=4) == 0

    # 3. Corners nằm ngoài biên ảnh -> không crash OpenCV, trả fallback theo số cột
    img_oob = np.full((1200, 900, 3), 240, dtype=np.uint8)
    c_oob = np.float32([[200, 1300], [700, 1300], [700, 1600], [200, 1600]])
    assert detect_header_rows(img_oob, c_oob, ys, columns=1) == 0
    assert detect_header_rows(img_oob, c_oob, ys, columns=4) == 1


def _write_synthetic_table_image(path: Path, with_title: bool):
    img = np.full((1000, 800, 3), 245, dtype=np.uint8)
    top_y = 220 if with_title else 90
    if with_title:
        cv2.putText(img, "PHIEU BAU CU", (290, top_y - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (15, 15, 15), 2)
    x0, x1 = 220, 580
    for r in range(5):
        y = top_y + r * 60
        cv2.line(img, (x0, y), (x1, y), (10, 10, 10), 2)
        if r < 4:
            cv2.putText(img, f"Ung vien {r+1}", (x0 + 25, y + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2)
    cv2.line(img, (x0, top_y), (x0, top_y + 240), (10, 10, 10), 2)
    cv2.line(img, (x1, top_y), (x1, top_y + 240), (10, 10, 10), 2)
    cv2.imwrite(str(path), img)


def test_explicit_header_rows_override_in_process():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        titled_img = tmp_path / "titled.png"
        untitled_img = tmp_path / "untitled.png"
        _write_synthetic_table_image(titled_img, with_title=True)
        _write_synthetic_table_image(untitled_img, with_title=False)

        # Có tiêu đề: auto -> bỏ 1 hàng (còn 3), ép header_rows=0 -> giữ cả 4 hàng
        assert process(titled_img, tmp_path / "t_auto", header_rows=None)["rows"] == 3
        assert process(titled_img, tmp_path / "t_force0", header_rows=0)["rows"] == 4

        # Không tiêu đề: auto -> giữ 4 hàng, ép header_rows=1 -> bỏ 1 hàng (còn 3)
        assert process(untitled_img, tmp_path / "u_auto", header_rows=None)["rows"] == 4
        assert process(untitled_img, tmp_path / "u_force1", header_rows=1)["rows"] == 3


def test_detect_header_rows_real_ballots_if_present():
    cases = [
        (BASE_DIR / "kịch bản 1(gạch tên)" / "kịch bản 1(gạch tên)" / "phiếu bầu gạch tên" / "226.1.heic", 1),
        (BASE_DIR / "kịch bản 1(gạch tên)" / "kịch bản 1(gạch tên)" / "phiếu bầu gạch tên" / "171.2.heic", 0),
        (BASE_DIR / "kịch bản 2(1 cột)" / "kịch bản 2(1 cột)" / "phiếu 1 cột" / "1.1.HEIC", 1),
        (BASE_DIR / "kịch bản 2(1 cột)" / "kịch bản 2(1 cột)" / "phiếu 1 cột" / "1.2.HEIC", 0),
        (BASE_DIR / "kich ban 3" / "kich ban 3 (2 cot)" / "2 cot" / "151.1.jpg", 1),
        (BASE_DIR / "kich ban 3" / "kich ban 3 (2 cot)" / "2 cot" / "151.2.jpg", 0),
        (BASE_DIR / "anh_thuc" / "dataset_nhieutrang_2loai" / "1.2.JPG", 1),
    ]
    checked = 0
    for path, expected in cases:
        if path.is_file():
            img = read_image(path)
            corners, _, _, xs, ys = find_table(img)
            got = detect_header_rows(img, corners, ys, columns=len(xs) - 1)
            assert got == expected, f"Sai trên {path}: got={got}, expected={expected}"
            checked += 1
    assert checked >= 1, "Không tìm thấy ảnh thật nào để kiểm tra"


def test_61_2_and_97_2_preserve_three_columns():
    kb2_dir = (
        BASE_DIR
        / "kịch bản 2(1 cột)"
        / "kịch bản 2(1 cột)"
        / "phiếu 1 cột"
    )
    for fname, exp_rows in [("61.2.heic", 11), ("97.2.heic", 8)]:
        p = kb2_dir / fname
        if p.is_file():
            img = read_image(p)
            _, _, _, xs, ys = find_table(img)
            assert len(xs) - 1 == 3, f"{fname}: expected 3 columns, got {len(xs) - 1}"
            assert len(ys) - 1 == exp_rows, f"{fname}: expected {exp_rows} rows, got {len(ys) - 1}"


def test_31_2_rotated_and_48_2_bowed_table():
    kb2_dir = (
        BASE_DIR
        / "kịch bản 2(1 cột)"
        / "kịch bản 2(1 cột)"
        / "phiếu 1 cột"
    )
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        for fname, exp_rows in [("31.2.HEIC", 3), ("48.2.HEIC", 14)]:
            p = kb2_dir / fname
            if p.is_file():
                summary = process(p, tmp_path / Path(fname).stem)
                assert summary["columns"] == 3, f"{fname}: expected 3 cols, got {summary['columns']}"
                assert summary["rows"] == exp_rows, f"{fname}: expected {exp_rows} rows, got {summary['rows']}"


if __name__ == "__main__":
    test_default_header_rows_is_none()
    test_detect_header_rows_synthetic_cases()
    test_rotated_low_title_and_keystone()
    test_light_desk_narrow_margin_and_oob_corners()
    test_explicit_header_rows_override_in_process()
    test_detect_header_rows_real_ballots_if_present()
    test_61_2_and_97_2_preserve_three_columns()
    test_31_2_rotated_and_48_2_bowed_table()
    print("ALL TESTS PASSED")
