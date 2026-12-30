import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps


if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass


# ============================================================
# 1. CẤU HÌNH (CHỈNH ĐƯỜNG DẪN TẠI ĐÂY KHI CHẠY TRÊN VS CODE)
# ============================================================

BASE_DIR = Path(__file__).parent.parent
DEFAULT_INPUT_DIR = BASE_DIR / "kịch bản 2(1 cột)"/"kịch bản 2(1 cột)"/"phiếu 1 cột"
DEFAULT_OUTPUT_ROOT = BASE_DIR / "outputs"

# Cắt vào trong mỗi cạnh ô 5 pixel trên ảnh đã nắn ở độ phân giải gốc.
INSET = 5

# None: tự động phát hiện bảng có hàng tiêu đề hay không từ dải chữ phía trên đỉnh bảng.
# Có thể đặt 0 hoặc 1 nếu muốn ép cứng số hàng tiêu đề bỏ qua.
HEADER_ROWS = None

cv2.setNumThreads(2)

try:
    from pillow_heif import register_heif_opener
except ImportError:
    HEIF_AVAILABLE = False
else:
    register_heif_opener()
    HEIF_AVAILABLE = True


# ============================================================
# 2. ĐỌC / LƯU ẢNH
# ============================================================

def read_image(path):
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy ảnh: {path}")

    if (
        path.suffix.lower() in {".heic", ".heif"}
        and not HEIF_AVAILABLE
    ):
        raise ImportError(
            "Cần cài pillow-heif để đọc HEIC: "
            "pip install pillow-heif"
        )

    # Pillow dùng để đọc ảnh và xử lý hướng xoay EXIF.
    # Dò bảng, nắn phối cảnh và crop thực hiện bằng OpenCV.
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        rgb = np.asarray(image)

    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def save_image(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    ok, encoded = cv2.imencode(path.suffix, image)

    if not ok:
        raise ValueError(f"Không thể lưu ảnh: {path}")

    encoded.tofile(str(path))


# ============================================================
# 3. SẮP XẾP GÓC VÀ NẮN PHỐI CẢNH
# ============================================================

def order_corners(points):
    points = np.asarray(
        points,
        dtype=np.float32,
    ).reshape(4, 2)

    # Dùng cho ảnh phiếu chụp theo chiều đứng.
    by_y = points[np.argsort(points[:, 1])]

    top = by_y[:2]
    top = top[np.argsort(top[:, 0])]

    bottom = by_y[2:]
    bottom = bottom[np.argsort(bottom[:, 0])]

    # Trên trái, trên phải, dưới phải, dưới trái.
    return np.array(
        [top[0], top[1], bottom[1], bottom[0]],
        dtype=np.float32,
    )


def rectify(image, corners):
    tl, tr, br, bl = order_corners(corners)

    width = int(round(max(
        np.linalg.norm(tr - tl),
        np.linalg.norm(br - bl),
    )))

    height = int(round(max(
        np.linalg.norm(bl - tl),
        np.linalg.norm(br - tr),
    )))

    if width < 2 or height < 2:
        raise ValueError("Bốn góc tạo thành vùng quá nhỏ.")

    destination = np.float32([
        [0, 0],
        [width - 1, 0],
        [width - 1, height - 1],
        [0, height - 1],
    ])

    matrix = cv2.getPerspectiveTransform(
        np.float32([tl, tr, br, bl]),
        destination,
    )

    warped = cv2.warpPerspective(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_CUBIC,
    )

    return warped, matrix


# ============================================================
# 4. DÒ ĐƯỜNG NGANG / DỌC TRÊN BẢNG THU NHỎ
# ============================================================

def grid_lines_robust(table):
    height, width = table.shape[:2]

    gray = cv2.cvtColor(table, cv2.COLOR_BGR2GRAY)

    ink = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        41,
        7,
    )

    ink = cv2.dilate(
        ink,
        np.ones((3, 3), dtype=np.uint8),
    )

    # Dùng kernel dài hơn (width // 2) để bỏ qua nét gạch tên bên trong ô
    horizontal = cv2.morphologyEx(
        ink,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (max(30, width // 2), 1),
        ),
    )

    vertical = cv2.morphologyEx(
        ink,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (1, max(25, height // 5)),
        ),
    )

    def centers(profile, threshold):
        indices = np.flatnonzero(profile >= threshold)

        if len(indices) == 0:
            return []

        merge_gap = min(
            12,
            max(3, round(len(profile) * 0.006)),
        )

        groups = np.split(
            indices,
            np.where(np.diff(indices) > merge_gap)[0] + 1,
        )

        return [
            int(round(np.average(
                group,
                weights=profile[group],
            )))
            for group in groups
        ]

    def add_edges(lines, size):
        # Tăng tolerance lên 3.5% (tối thiểu 14px) để không bắt nhầm viền ngoài của bảng hẹp thành cột mới
        tolerance = max(14, round(size * 0.035))

        inner = [
            position
            for position in lines
            if tolerance < position < size - 1 - tolerance
        ]

        return [0, *inner, size - 1]

    def remove_split_row_lines(lines):
        # Loại bỏ nét gạch tên kéo dài (> 72% width) bị bắt nhầm thành vạch chia hàng,
        # làm 1 hàng bình thường bị tách đôi thành 2 khoảng nhỏ có tổng xấp xỉ chiều cao 1 hàng.
        if len(lines) < 4:
            return lines

        gaps = np.diff(lines)
        ref_gap = float(np.median(gaps))

        if ref_gap <= 0:
            return lines

        kept = [lines[0]]

        for idx in range(1, len(lines) - 1):
            y = lines[idx]
            prev_gap = y - kept[-1]
            next_gap = lines[idx + 1] - y

            if (
                prev_gap < 0.68 * ref_gap
                and next_gap < 0.68 * ref_gap
                and 0.80 * ref_gap <= (prev_gap + next_gap) <= 1.25 * ref_gap
            ):
                continue

            kept.append(y)

        kept.append(lines[-1])
        return kept

    def recover_curved_row_lines(lines, horiz_mask):
        # Khôi phục vạch kẻ hàng bị cong nhẹ (do giấy phồng/kê trên xấp tài liệu như 48.2.HEIC)
        # làm khoảng cách nhảy vọt ~2 lần chiều cao 1 hàng chuẩn.
        if len(lines) < 4:
            return lines, horiz_mask

        gaps = np.diff(lines)
        ref_gap = float(np.median(gaps))
        if ref_gap <= 0 or gaps.max() <= 1.5 * ref_gap:
            return lines, horiz_mask

        short_h = cv2.morphologyEx(
            ink,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_RECT, (max(25, width // 6), 1)),
        )
        short_h = cv2.dilate(short_h, np.ones((3, 1), dtype=np.uint8))
        short_prof = np.count_nonzero(short_h, axis=1)

        rebuilt = [lines[0]]
        recovered = False
        for idx in range(len(lines) - 1):
            y0, y1 = lines[idx], lines[idx + 1]
            gap = y1 - y0
            if 1.75 * ref_gap <= gap <= 2.35 * ref_gap:
                lo = int(round(y0 + 0.35 * gap))
                hi = int(round(y1 - 0.35 * gap))
                if hi > lo and short_prof[lo:hi].max() >= width * 0.65:
                    rebuilt.append(lo + int(np.argmax(short_prof[lo:hi])))
                    recovered = True
            rebuilt.append(y1)

        if recovered:
            horiz_mask = np.maximum(horiz_mask, short_h)
        return rebuilt, horiz_mask

    xs = centers(
        np.count_nonzero(vertical, axis=0),
        height * 0.45,
    )

    # Đường kẻ hàng thật luôn chạy hết chiều ngang bảng (> 72% width), giúp loại bỏ nét gạch tên
    ys = centers(
        np.count_nonzero(horizontal, axis=1),
        width * 0.72,
    )

    ys_clean = remove_split_row_lines(add_edges(ys, height))
    ys_clean, horizontal = recover_curved_row_lines(ys_clean, horizontal)

    return (
        add_edges(xs, width),
        ys_clean,
        horizontal,
        vertical,
    )


# ============================================================
# 5. TÌM BẢNG TỰ ĐỘNG
# ============================================================

def find_table(image):
    original_h, original_w = image.shape[:2]

    for max_side in (1400, 1800):
        scale = min(
            1.0,
            max_side / max(original_h, original_w),
        )

        work = cv2.resize(
            image,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_AREA,
        )

        work_h, work_w = work.shape[:2]

        gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
        image_area = work_h * work_w
        candidates = []

        for threshold_c in (7, 4, 2, 12):
            ink = cv2.adaptiveThreshold(
                gray,
                255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY_INV,
                41,
                threshold_c,
            )

            ink = cv2.morphologyEx(
                ink,
                cv2.MORPH_CLOSE,
                np.ones((3, 3), dtype=np.uint8),
            )

            contours, _ = cv2.findContours(
                ink,
                cv2.RETR_LIST,
                cv2.CHAIN_APPROX_SIMPLE,
            )

            for contour in contours:
                area = cv2.contourArea(contour)

                # Hạ ngưỡng tối thiểu xuống 0.008 để bắt được bảng 1 cột ít hàng
                if not (
                    0.008 * image_area
                    < area
                    < 0.95 * image_area
                ):
                    continue

                perimeter = cv2.arcLength(contour, True)

                # Thử nhiều mức làm mượt đa giác để chịu được cạnh giấy hơi cong
                polygon = None
                for eps_factor in (0.015, 0.025, 0.035):
                    approx = cv2.approxPolyDP(
                        contour,
                        eps_factor * perimeter,
                        True,
                    )
                    if len(approx) == 4 and cv2.isContourConvex(approx):
                        polygon = approx
                        break

                if polygon is None:
                    continue

                corners_small = order_corners(polygon)
                small_table, _ = rectify(work, corners_small)

                if min(small_table.shape[:2]) < 30:
                    continue

                (
                    xs_small,
                    ys_small,
                    horizontal,
                    vertical,
                ) = grid_lines_robust(small_table)

                columns = len(xs_small) - 1
                rows = len(ys_small) - 1

                if columns not in (1, 3, 4) or rows < 3:
                    continue

                row_gaps = np.diff(ys_small)
                median_gap = np.median(row_gaps)

                if (
                    row_gaps.min() < 0.55 * median_gap
                    or row_gaps.max() > 1.5 * median_gap
                    or min(np.diff(xs_small))
                    < 0.05 * small_table.shape[1]
                ):
                    continue

                hs, ws = small_table.shape[:2]

                horizontal_profile = (
                    np.count_nonzero(horizontal, axis=1) / ws
                )

                vertical_profile = (
                    np.count_nonzero(vertical, axis=0) / hs
                )

                horizontal_support = [
                    horizontal_profile[
                        max(0, y - 3):min(hs, y + 4)
                    ].max()
                    for y in ys_small[1:-1]
                ]

                vertical_support = [
                    vertical_profile[
                        max(0, x - 3):min(ws, x + 4)
                    ].max()
                    for x in xs_small[1:-1]
                ]

                if min(horizontal_support, default=0) < 0.65:
                    continue

                if (
                    columns in (3, 4)
                    and min(vertical_support, default=0) < 0.40
                ):
                    continue

                # Ưu tiên khung bám sát 4 cạnh viền thật của bảng, tránh viền nhiễu phình rộng ở ngưỡng c=2 làm lệch phối cảnh mất vạch dọc
                edge_band = max(7, round(min(hs, ws) * 0.015))
                border_ok = min(
                    horizontal_profile[:edge_band].max(),
                    horizontal_profile[hs - edge_band:].max(),
                    vertical_profile[:edge_band].max(),
                    vertical_profile[ws - edge_band:].max(),
                ) >= 0.35

                candidates.append((
                    (border_ok, area),
                    corners_small,
                    xs_small,
                    ys_small,
                    (hs, ws),
                ))

        if not candidates:
            continue

        (
            _,
            corners_small,
            xs_small,
            ys_small,
            (hs, ws),
        ) = max(candidates, key=lambda item: item[0])

        corners = corners_small * np.float32([
            original_w / work_w,
            original_h / work_h,
        ])

        table, matrix = rectify(image, corners)
        height, width = table.shape[:2]

        xs = [
            int(round(x * (width - 1) / (ws - 1)))
            for x in xs_small
        ]

        ys = [
            int(round(y * (height - 1) / (hs - 1)))
            for y in ys_small
        ]

        return corners, table, matrix, xs, ys

    raise RuntimeError(
        "Không tìm được bảng 1, 3 hoặc 4 cột có lưới hợp lệ "
        "sau khi thử nhiều ngưỡng. Cần kiểm tra ảnh hoặc "
        "cung cấp corners."
    )


# ============================================================
# 6. TẠO ẢNH XEM NHANH CÁC Ô ĐÃ CROP
# ============================================================

def contact_sheet(crops, tile_width=600, tile_height=90):
    sheet = np.full(
        (len(crops) * tile_height, tile_width, 3),
        245,
        dtype=np.uint8,
    )

    for index, (label, crop) in enumerate(crops):
        scale = min(
            (tile_width - 110) / crop.shape[1],
            (tile_height - 12) / crop.shape[0],
        )

        resized = cv2.resize(
            crop,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_AREA,
        )

        y = (
            index * tile_height
            + (tile_height - resized.shape[0]) // 2
        )

        sheet[
            y:y + resized.shape[0],
            105:105 + resized.shape[1],
        ] = resized

        cv2.putText(
            sheet,
            label,
            (8, index * tile_height + tile_height // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (30, 30, 30),
            1,
            cv2.LINE_AA,
        )

    return sheet


# ============================================================
# 7. CROP VÀ LƯU TỪNG Ô
# ============================================================

def detect_header_rows(image, corners, ys, columns):
    if len(ys) - 1 <= 1:
        return 0

    corners = order_corners(corners)
    tl, tr = corners[0], corners[1]
    ih, iw = image.shape[:2]
    row_h = float(np.median(np.diff(ys)))
    u = tr - tl
    top_w = float(np.linalg.norm(u))

    strip_w = int(round(0.5 * top_w))
    strip_h = int(round((1.15 - 0.18) * row_h))
    if strip_w < 10 or strip_h < 6 or row_h < 6:
        # shortcut: bảng quá nhỏ hoặc không hợp lệ, nâng cấp lên kiểm tra trực tiếp dòng 1 của bảng nếu cần
        return 1 if columns in (3, 4) else 0

    up_normal = np.array([u[1], -u[0]], dtype=np.float32) / top_w
    p_left = tl + 0.25 * u
    p_right = tl + 0.75 * u
    quad_tl = p_left + 1.15 * row_h * up_normal
    quad_tr = p_right + 1.15 * row_h * up_normal
    quad_br = p_right + 0.18 * row_h * up_normal
    quad_bl = p_left + 0.18 * row_h * up_normal

    t = np.linspace(0.0, 1.0, strip_h, dtype=np.float32)[:, None]
    left_pts = quad_tl + t * (quad_bl - quad_tl)
    right_pts = quad_tr + t * (quad_br - quad_tr)
    in_frame = (
        (left_pts[:, 0] >= 0)
        & (left_pts[:, 0] < iw)
        & (left_pts[:, 1] >= 0)
        & (left_pts[:, 1] < ih)
        & (right_pts[:, 0] >= 0)
        & (right_pts[:, 0] < iw)
        & (right_pts[:, 1] >= 0)
        & (right_pts[:, 1] < ih)
    )
    valid_idx = np.flatnonzero(in_frame)
    if len(valid_idx) < 6:
        # shortcut: ảnh cắt sát mép đỉnh bảng không còn lề giấy phía trên, nâng cấp lên kiểm tra trực tiếp dòng 1 của bảng nếu gặp kiểu ảnh này
        return 1 if columns in (3, 4) else 0

    dst = np.float32([
        [0, 0],
        [strip_w - 1, 0],
        [strip_w - 1, strip_h - 1],
        [0, strip_h - 1],
    ])
    mat = cv2.getPerspectiveTransform(
        np.float32([quad_tl, quad_tr, quad_br, quad_bl]),
        dst,
    )
    warped = cv2.warpPerspective(image, mat, (strip_w, strip_h), flags=cv2.INTER_LINEAR)
    roi = cv2.cvtColor(warped[valid_idx[0] : valid_idx[-1] + 1, :], cv2.COLOR_BGR2GRAY)

    paper_level = float(np.percentile(roi[-5:, :], 90))
    trimmed = False
    for y in range(roi.shape[0] - 1, -1, -1):
        if float(np.percentile(roi[y, :], 90)) < 0.82 * paper_level:
            roi = roi[y + 3 :, :]
            trimmed = True
            break

    if roi.shape[0] < 6:
        return 0

    ink = cv2.adaptiveThreshold(
        roi,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        41,
        10,
    )
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((2, 2), dtype=np.uint8))

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(ink)
    interior_pixels = 0
    roi_w = roi.shape[1]
    for lbl in range(1, num_labels):
        top = int(stats[lbl, cv2.CC_STAT_TOP])
        comp_w = int(stats[lbl, cv2.CC_STAT_WIDTH])
        if comp_w >= 0.55 * roi_w:
            continue
        if trimmed and top <= 1:
            continue
        interior_pixels += int(stats[lbl, cv2.CC_STAT_AREA])

    return 1 if (interior_pixels / roi.size) >= 0.008 else 0


def rotate_landscape_upright(image):
    """Xoay ảnh chụp ngang (w > h) về đúng chiều đứng có mã QR ở góc trên bên trái."""
    best_img = None
    best_blobs = -1
    for rot_code in (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE):
        cand = cv2.rotate(image, rot_code)
        h, w = cand.shape[:2]
        tl_gray = cv2.cvtColor(cand[: h // 5, : w // 4], cv2.COLOR_BGR2GRAY)
        tl_bin = cv2.adaptiveThreshold(
            tl_gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            41,
            10,
        )
        tl_bin = cv2.morphologyEx(tl_bin, cv2.MORPH_OPEN, np.ones((2, 2), dtype=np.uint8))
        n_cc, _, stats, _ = cv2.connectedComponentsWithStats(tl_bin)
        qr_blobs = sum(
            1 for i in range(1, n_cc) if 8 <= int(stats[i, cv2.CC_STAT_AREA]) <= 2000
        )
        if qr_blobs > best_blobs:
            best_blobs = qr_blobs
            best_img = cand
    return best_img


def process(
    path,
    output_root,
    corners=None,
    header_rows=None,
    inset=5,
):
    image = read_image(path)

    if corners is None:
        try:
            corners, table, matrix, xs, ys = find_table(image)
        except RuntimeError:
            if image.shape[1] <= image.shape[0]:
                raise
            image = rotate_landscape_upright(image)
            corners, table, matrix, xs, ys = find_table(image)

    else:
        # corners phải là bốn góc của BẢNG, không phải tờ giấy.
        corners = order_corners(corners)
        table, matrix = rectify(image, corners)

        height, width = table.shape[:2]
        scale = min(1.0, 1400 / max(height, width))

        small_table = cv2.resize(
            table,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_AREA,
        )

        xs_small, ys_small, _, _ = grid_lines_robust(small_table)
        hs, ws = small_table.shape[:2]

        xs = [
            int(round(x * (width - 1) / (ws - 1)))
            for x in xs_small
        ]
        ys = [
            int(round(y * (height - 1) / (hs - 1)))
            for y in ys_small
        ]

    columns = len(xs) - 1

    if columns not in (1, 3, 4):
        raise ValueError(
            f"Phát hiện {columns} cột; chỉ hỗ trợ bảng 1, 3 hoặc 4 cột."
        )

    if header_rows is None:
        header_rows = detect_header_rows(image, corners, ys, columns)

    if not 0 <= header_rows < len(ys) - 1:
        raise ValueError("Số hàng tiêu đề không hợp lệ.")

    if inset < 0:
        raise ValueError("inset phải lớn hơn hoặc bằng 0.")

    output = Path(output_root) / Path(path).stem
    output.mkdir(parents=True, exist_ok=False)

    save_image(output / "table_rectified.png", table)

    overlay = image.copy()

    cv2.polylines(
        overlay,
        [corners.astype(np.int32)],
        True,
        (0, 0, 255),
        4,
    )

    save_image(output / "table_detected.jpg", overlay)

    annotated = table.copy()
    inverse = np.linalg.inv(matrix)

    records = []
    name_crops = []
    mark_crops = []

    if columns == 4:
        categories = ["index", "names", "agree", "disagree"]
    elif columns == 3:
        categories = ["index", "names", "agree"]
    else:
        categories = ["names"]

    for grid_row in range(header_rows, len(ys) - 1):
        row = grid_row - header_rows + 1

        for col, category in enumerate(categories):
            x0 = xs[col] + inset
            x1 = xs[col + 1] - inset
            y0 = ys[grid_row] + inset
            y1 = ys[grid_row + 1] - inset

            if x1 <= x0 or y1 <= y0:
                raise RuntimeError(
                    f"Ô quá nhỏ: hàng={row}, cột={category}, "
                    f"width={x1 - x0}, height={y1 - y0}, "
                    f"inset={inset}"
                )

            # Crop trực tiếp từ ảnh màu đã nắn phối cảnh.
            crop = table[y0:y1, x0:x1].copy()

            relative = Path(category) / f"row_{row:02d}.png"
            save_image(output / relative, crop)

            polygon = np.float32([[
                [x0, y0],
                [x1, y0],
                [x1, y1],
                [x0, y1],
            ]])

            original_polygon = cv2.perspectiveTransform(
                polygon,
                inverse,
            )[0]

            records.append({
                "row": row,
                "column": col,
                "category": category,
                "file": relative.as_posix(),
                "bbox_rectified_xyxy": [x0, y0, x1, y1],
                "polygon_original_xy": original_polygon.tolist(),
            })

            cv2.rectangle(
                annotated,
                (x0, y0),
                (x1, y1),
                (0, 180, 0),
                2,
            )

            cv2.putText(
                annotated,
                f"{row}:{category}",
                (x0 + 4, y0 + 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 0, 220),
                1,
                cv2.LINE_AA,
            )

            if category == "names":
                name_crops.append((f"Row {row:02d}", crop))

            elif category in ("agree", "disagree"):
                mark_crops.append((
                    f"{row:02d} {category}",
                    crop,
                ))

    save_image(output / "grid_preview.jpg", annotated)

    save_image(
        output / "names_preview.jpg",
        contact_sheet(name_crops),
    )

    if mark_crops:
        save_image(
            output / "marks_preview.jpg",
            contact_sheet(
                mark_crops,
                tile_width=400,
                tile_height=80,
            ),
        )

    manifest = {
        "source": str(Path(path).resolve()),
        "table_corners_xy": corners.tolist(),
        "homography": matrix.tolist(),
        "x_lines": xs,
        "y_lines": ys,
        "header_rows": header_rows,
        "data_rows": len(name_crops),
        "columns": columns,
        "inset_pixels": inset,
        "cells": records,
    }

    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    summary = {
        "output": str(output),
        "rows": len(name_crops),
        "columns": columns,
        "cells": len(records),
    }

    print(json.dumps(summary, ensure_ascii=False))
    return summary


# ============================================================
# 8. CHẠY TOÀN BỘ THƯ MỤC
# ============================================================

def run_crop(
    input_dir=DEFAULT_INPUT_DIR,
    output_root=DEFAULT_OUTPUT_ROOT,
    header_rows=HEADER_ROWS,
    inset=INSET,
):
    start_time = time.perf_counter()
    input_dir = Path(input_dir)
    output_dir = Path(output_root) / (
        "img_crop_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )

    if not input_dir.is_dir():
        raise FileNotFoundError(
            f"Không tìm thấy thư mục: {input_dir}\n"
            "Hãy sửa DEFAULT_INPUT_DIR ở đầu file crop_img.py hoặc truyền --input-dir."
        )

    extensions = {".jpg", ".jpeg", ".png", ".heic", ".heif"}

    paths = sorted(
        path
        for path in input_dir.iterdir()
        if path.is_file() and path.suffix.lower() in extensions
    )

    if not paths:
        raise FileNotFoundError(
            f"Không tìm thấy ảnh trong: {input_dir}"
        )

    # Tránh hai ảnh khác đuôi nhưng cùng tên ghi vào chung một thư mục.
    stems = [path.stem.casefold() for path in paths]

    if len(stems) != len(set(stems)):
        raise ValueError(
            "Có ảnh trùng tên nhưng khác đuôi. "
            "Hãy đổi tên chúng trước khi chạy."
        )

    output_dir.mkdir(parents=True, exist_ok=False)

    report = []

    for index, path in enumerate(paths, start=1):
        print(f"\n[{index}/{len(paths)}] {path.name}")

        try:
            summary = process(
                path,
                output_dir,
                header_rows=header_rows,
                inset=inset,
            )

            report.append({
                "file": path.name,
                "ok": True,
                **summary,
            })

        except Exception as error:
            print(f"LỖI: {path.name}\n{error}")

            report.append({
                "file": path.name,
                "ok": False,
                "error": str(error),
            })

        # Ghi sau mỗi ảnh để giữ được tiến độ nếu phiên bị ngắt.
        (output_dir / "crop_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    elapsed = time.perf_counter() - start_time
    success_count = sum(item["ok"] for item in report)

    print("\n========== KẾT QUẢ ==========")
    print(f"Thành công: {success_count}/{len(paths)}")
    print(f"Số ảnh lỗi: {len(paths) - success_count}")
    print(f"Tổng thời gian crop: {elapsed:.2f} giây (trung bình {elapsed / max(len(paths), 1):.3f} s/ảnh)")
    print("Output:", output_dir)

    return output_dir


def main():
    parser = argparse.ArgumentParser(
        description="Dò bảng, nắn phối cảnh và crop từng ô phiếu."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help="Thư mục chứa ảnh phiếu đầu vào",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Thư mục gốc lưu kết quả crop",
    )
    parser.add_argument(
        "--inset",
        type=int,
        default=INSET,
        help="Số pixel cắt lùi vào mỗi cạnh ô (mặc định: 5)",
    )
    parser.add_argument(
        "--header-rows",
        type=int,
        default=HEADER_ROWS,
        help="Số hàng tiêu đề bỏ qua (mặc định: tự động nhận biết 0 hoặc 1)",
    )
    args = parser.parse_args()

    run_crop(
        input_dir=args.input_dir,
        output_root=args.output_root,
        header_rows=args.header_rows,
        inset=args.inset,
    )


if __name__ == "__main__":
    main()