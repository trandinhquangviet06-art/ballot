import argparse
import sys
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
DEFAULT_INPUT_DIR = BASE_DIR / "Data_train-20261209T071411Z-1-001" / "Data_train"
DEFAULT_OUTPUT_ROOT = BASE_DIR / "outputs"

# Cắt vào trong mỗi cạnh ô 5 pixel trên ảnh đã nắn ở độ phân giải gốc.
INSET = 5

# None: bảng 3 hoặc 4 cột bỏ 1 hàng tiêu đề; bảng 1 cột không bỏ.
# Có thể đặt 0 hoặc 1 nếu biết chính xác cấu trúc bảng.
HEADER_ROWS = 1

# Số bắt đầu đánh tên file cho từng thư mục đầu ra
START_NAME_INDEX = 3000
START_X_INDEX = 1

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

    xs = centers(
        np.count_nonzero(vertical, axis=0),
        height * 0.45,
    )

    # Đường kẻ hàng thật luôn chạy hết chiều ngang bảng (> 72% width), giúp loại bỏ nét gạch tên
    ys = centers(
        np.count_nonzero(horizontal, axis=1),
        width * 0.72,
    )

    return (
        add_edges(xs, width),
        add_edges(ys, height),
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

                candidates.append((
                    area,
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
# 6. CROP VÀ LƯU GỘP VÀO 2 THƯ MỤC: name & X
# ============================================================

def process(
    path,
    name_dir,
    x_dir,
    name_counter,
    x_counter,
    corners=None,
    header_rows=None,
    inset=5,
):
    image = read_image(path)

    if corners is None:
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
        header_rows = 1 if columns in (3, 4) else 0

    if not 0 <= header_rows < len(ys) - 1:
        raise ValueError("Số hàng tiêu đề không hợp lệ.")

    if inset < 0:
        raise ValueError("inset phải lớn hơn hoặc bằng 0.")

    if columns == 4:
        categories = ["index", "names", "agree", "disagree"]
    elif columns == 3:
        categories = ["index", "names", "agree"]
    else:
        categories = ["names"]

    # Kiểm tra trước toàn bộ kích thước ô của ảnh này để tránh ghi dở dang nếu lỗi
    crops_to_save = []
    for grid_row in range(header_rows, len(ys) - 1):
        row = grid_row - header_rows + 1

        for col, category in enumerate(categories):
            if category == "index":
                continue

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

            crop = table[y0:y1, x0:x1].copy()
            crops_to_save.append((category, crop))

    saved_names = 0
    saved_x = 0

    for category, crop in crops_to_save:
        if category == "names":
            save_image(name_dir / f"{name_counter}.png", crop)
            name_counter += 1
            saved_names += 1
        elif category in ("agree", "disagree"):
            save_image(x_dir / f"{x_counter}.png", crop)
            x_counter += 1
            saved_x += 1

    print(
        f"Đã lưu: +{saved_names} ảnh name (tới {name_counter - 1}), "
        f"+{saved_x} ảnh X (tới {x_counter - 1})"
    )

    return name_counter, x_counter, saved_names, saved_x


# ============================================================
# 7. CHẠY TOÀN BỘ THƯ MỤC
# ============================================================

def run_crop(
    input_dir=DEFAULT_INPUT_DIR,
    output_root=DEFAULT_OUTPUT_ROOT,
    header_rows=HEADER_ROWS,
    inset=INSET,
    start_name_index=START_NAME_INDEX,
    start_x_index=START_X_INDEX,
):
    input_dir = Path(input_dir)
    output_dir = Path(output_root) / (
        "img_crop_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )

    if not input_dir.is_dir():
        raise FileNotFoundError(
            f"Không tìm thấy thư mục: {input_dir}\n"
            "Hãy sửa DEFAULT_INPUT_DIR ở đầu file hoặc truyền --input-dir."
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

    name_dir = output_dir / "name"
    x_dir = output_dir / "X"
    name_dir.mkdir(parents=True, exist_ok=False)
    x_dir.mkdir(parents=True, exist_ok=False)

    name_counter = start_name_index
    x_counter = start_x_index
    success_count = 0

    for index, path in enumerate(paths, start=1):
        print(f"\n[{index}/{len(paths)}] {path.name}")

        try:
            name_counter, x_counter, _, _ = process(
                path,
                name_dir=name_dir,
                x_dir=x_dir,
                name_counter=name_counter,
                x_counter=x_counter,
                header_rows=header_rows,
                inset=inset,
            )
            success_count += 1

        except Exception as error:
            print(f"LỖI: {path.name}\n{error}")

    total_names = name_counter - start_name_index
    total_x = x_counter - start_x_index

    print("\n========== KẾT QUẢ ==========")
    print(f"Thành công: {success_count}/{len(paths)} ảnh phiếu")
    print(f"Số ảnh lỗi: {len(paths) - success_count}")
    print(
        f"Thư mục name: {total_names} ảnh "
        f"({start_name_index} -> {name_counter - 1})"
        if total_names > 0
        else "Thư mục name: 0 ảnh"
    )
    print(
        f"Thư mục X:    {total_x} ảnh "
        f"({start_x_index} -> {x_counter - 1})"
        if total_x > 0
        else "Thư mục X:    0 ảnh"
    )
    print("Output:", output_dir)

    return output_dir


def main():
    parser = argparse.ArgumentParser(
        description="Dò bảng, nắn phối cảnh và crop gộp chung vào 2 thư mục name và X."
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
        help="Số hàng tiêu đề bỏ qua (mặc định: 1)",
    )
    parser.add_argument(
        "--start-name",
        type=int,
        default=START_NAME_INDEX,
        help="Số thứ tự bắt đầu của ảnh trong thư mục name (mặc định: 1816)",
    )
    parser.add_argument(
        "--start-x",
        type=int,
        default=START_X_INDEX,
        help="Số thứ tự bắt đầu của ảnh trong thư mục X (mặc định: 1)",
    )
    args = parser.parse_args()

    run_crop(
        input_dir=args.input_dir,
        output_root=args.output_root,
        header_rows=args.header_rows,
        inset=args.inset,
        start_name_index=args.start_name,
        start_x_index=args.start_x,
    )


if __name__ == "__main__":
    main()