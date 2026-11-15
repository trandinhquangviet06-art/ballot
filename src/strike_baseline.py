import json
import sys
import torch
import torch.nn as nn
import time
from pathlib import Path

from PIL import Image, ImageOps
from torchvision import transforms
from torchvision.models import resnet18
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)
root_dir = Path(__file__).parent.parent

sys.path.insert(0, str(root_dir))
from benchmark import (
    count_parameters,
    file_size,
    benchmark_latency,
    get_memory_usage,
    get_flops,
)
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)
class LetterboxResize:
    def __init__(self, size=(128, 512), fill=(255, 255, 255)):
        self.height, self.width = size
        self.fill = fill

    def __call__(self, image):
        image = ImageOps.exif_transpose(image).convert("RGB")
        src_w, src_h = image.size

        # Resize giữ nguyên tỉ lệ ảnh.
        scale = min(self.width / src_w, self.height / src_h)
        new_w = max(1, int(round(src_w * scale)))
        new_h = max(1, int(round(src_h * scale)))

        resized = image.resize(
            (new_w, new_h),
            Image.Resampling.BICUBIC,
        )

        # Đặt ảnh vào giữa khung nền trắng.
        canvas = Image.new(
            "RGB",
            (self.width, self.height),
            color=self.fill,
        )
        left = (self.width - new_w) // 2
        top = (self.height - new_h) // 2
        canvas.paste(resized, (left, top))
        return canvas


transform = transforms.Compose([
    LetterboxResize((128, 512), fill=(255, 255, 255)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])
path_model = root_dir / "models" /"weights_resnet18" / "resnet18_strike_weights.pth"
dataset_dir = root_dir / "strike" / "train_data"
test_annotation = dataset_dir / "test_annotation.txt"
output_path = (root_dir/ "outputs"/ "strike_baseline.json")
output_path = (root_dir/ "outputs"/ "strike_baseline.json")
model = resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, 2)
state_dict = torch.load(path_model, map_location=device)
model.load_state_dict(state_dict)
model.to(device)
model.eval()
transform = transforms.Compose([
    LetterboxResize(
        (128, 512),
        fill=(255, 255, 255)
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485,0.456,0.406],
        std=[0.229,0.224,0.225],
    ),
])
samples = []

with open(test_annotation,"r",encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        full_img_path = dataset_dir / parts[0]
        ground_truth = int(parts[1])
        samples.append((full_img_path, ground_truth))
print(f"so luong mau test: {len(samples)}")
y_true = []
y_pred = []

latencies = []
if device.type == "cuda":
    torch.cuda.reset_peak_memory_stats()
# warmup
dummy = torch.randn(
    1,
    3,
    128,
    512,
).to(device)
with torch.no_grad():
    for _ in range(20):
        _ = model(dummy)
if device.type == "cuda":
    torch.cuda.synchronize()
start_total = time.perf_counter()
with torch.no_grad():
    for image_path, label in samples:
        image = Image.open(image_path).convert("RGB")
        image = transform(image).unsqueeze(0).to(device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        logits = model(image)
        if device.type == "cuda":
            torch.cuda.synchronize()
        end = time.perf_counter()
        latencies.append((end - start)*1000)
        pred = torch.argmax(logits, dim=1).item()
        y_true.append(label)
        y_pred.append(pred)
end_total = time.perf_counter()
if device.type == "cuda":
    torch.cuda.synchronize()
accuracy = accuracy_score(y_true, y_pred)
precision_macro = precision_score(y_true, y_pred, average="macro", zero_division=0)
recall_macro = recall_score(y_true, y_pred, average="macro", zero_division=0)
f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
precision_weighted = precision_score(y_true, y_pred, average="weighted", zero_division=0)
recall_weighted = recall_score(y_true, y_pred, average="weighted", zero_division=0)
f1_weighted = f1_score(y_true, y_pred, average="weighted", zero_division=0)
cm = confusion_matrix(y_true, y_pred)
total_time = (
    end_total - start_total
)
e2e_latency_ms = (
    total_time
    / len(samples)
    * 1000
)
throughput = (
    len(samples)
    / total_time
)
params_info = count_parameters(
    model
)
model_size_mb = file_size(
    path_model
)
example_input = torch.randn(
    1,
    3,
    128,
    512,
).to(device)
flops_info = get_flops(
    model,
    example_input
)
latency_info = benchmark_latency(
    model,
    example_input,
    device
)
memory_info = get_memory_usage()
result = {
    "model": "ResNet18-Strike",
    "device": str(device),
    "test_samples": len(samples),
    "accuracy": accuracy,
    "precision_macro": precision_macro,
    "recall_macro": recall_macro,
    "f1_macro": f1_macro,
    "precision_weighted": precision_weighted,
    "recall_weighted": recall_weighted,
    "f1_weighted": f1_weighted,
    "e2e_latency_ms": e2e_latency_ms,
    "e2e_throughput_img_s": throughput,
    "model_size_MB": model_size_mb,
    **params_info,
    **flops_info,
    **latency_info,
    **memory_info,
}
print(f"Device       : {device}")
print(f"Samples      : {len(samples)}")

print("\n--- Metrics ---")

print(f"Accuracy     : {accuracy:.4f}")

print(
    f"Precision(M) : "
    f"{precision_macro:.4f}"
)

print(
    f"Recall(M)    : "
    f"{recall_macro:.4f}"
)

print(
    f"Macro F1     : "
    f"{f1_macro:.4f}"
)
print(
    f"Weighted F1  : "
    f"{f1_weighted:.4f}"
)
print("\n--- Confusion Matrix ---")
print(cm)
print("\n--- Classification Report ---")
print(
    classification_report(
        y_true,
        y_pred,
        target_names=[
            "strike",
            "non_strike"
        ],
        zero_division=0
    )
)
print("\n--- Edge Performance ---")
print(
    f"E2E latency  : "
    f"{e2e_latency_ms:.3f} ms/image"
)
print(
    f"Throughput   : "
    f"{throughput:.2f} img/s"
)
print("\n--- Model Info ---")
for k, v in params_info.items():
    print(f"{k}: {v}")
print(
    f"Model size   : "
    f"{model_size_mb:.2f} MB"
)
print("\n--- FLOPs ---")
for k, v in flops_info.items():
    print(f"{k}: {v}")
print("\n--- Forward latency ---")
for k, v in latency_info.items():
    print(f"{k}: {v}")
print("\n--- Memory ---")
for k, v in memory_info.items():
    print(f"{k}: {v}")
with open(output_path,"w",encoding="utf-8") as f:
    json.dump(result, f, indent=4, ensure_ascii=False)
print(f"\nSaved to: {output_path}")
        

