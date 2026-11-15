from pathlib import Path
import shutil

# ============================================================
# CONFIG
# ============================================================

root_dir = Path(__file__).parent.parent

dataset_dir = root_dir / "dataset"

annotation_path = dataset_dir / "test_annotation.txt"

output_dir = dataset_dir / "test_images"

output_dir.mkdir(
    parents=True,
    exist_ok=True
)

# ============================================================
# COPY IMAGES
# ============================================================

copied = 0
missing = 0

with open(
    annotation_path,
    "r",
    encoding="utf-8"
) as f:

    for line in f:

        line = line.strip()

        if not line:
            continue

        # Format:
        # images/117535.jpg Giáp Lương Nguyên
        parts = line.split(maxsplit=1)

        image_rel_path = parts[0]

        src_path = dataset_dir / image_rel_path

        if not src_path.exists():
            print(f"Không tìm thấy: {src_path}")
            missing += 1
            continue

        dst_path = output_dir / src_path.name

        shutil.copy2(
            src_path,
            dst_path
        )

        copied += 1


print("\n========== DONE ==========")

print(f"Copied : {copied}")
print(f"Missing: {missing}")
print(f"Output : {output_dir}")