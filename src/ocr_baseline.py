import json
import torch
from jiwer import cer, wer
import time
from pathlib import Path
import sys
root_dir = Path(__file__).parent.parent
sys.path.insert(0, str(root_dir))
sys.path.insert(0, str(root_dir / "VietNameOCR"))
from predict import VietNameOCR

from benchmark import (
    count_parameters,
    file_size,
    benchmark_latency,
    get_memory_usage,
    get_flops,
)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
path_model = root_dir / "models" / "mobilenet_svtr_ctc.pth"
test_annotation = (
    root_dir
    / "dataset"
    / "test_annotation.txt"
)

output_path = (
    root_dir
    / "outputs"
    / "vietnameocr_baseline.json"
)

output_path.parent.mkdir(
    parents=True,
    exist_ok=True
)
ocr = VietNameOCR(
    config_path=root_dir / "config_mobilenet_svtr_ctc.yml",
    weights_path=path_model,
    device=device
)
model = ocr.model
path_img= root_dir / "dataset" /  "images" / "1000.jpg"
txt = ocr.predict(str(path_img))
print(txt)
samples = []

with open(test_annotation,"r",encoding="utf-8") as f:
    for line in f:

        line = line.strip()

        if not line:
            continue
        parts = line.split(maxsplit=1)
        img_path = parts[0]
        ground_truth = parts[1]
        full_img_path = (
            root_dir
            / "dataset"
            / img_path
        )

        samples.append(
            (
                full_img_path,
                ground_truth
            )
        )
print(f"Test samples: {len(samples)}")
ground_truths = []
predictions = []

if device.type == "cuda":
    torch.cuda.reset_peak_memory_stats()
start_total = time.perf_counter()
for img_path, ground_truth in samples:
    pred_text = ocr.predict(str(img_path))
    ground_truths.append(ground_truth.strip())
    predictions.append(pred_text.strip())
if device.type == "cuda":
    torch.cuda.synchronize()
end_total = time.perf_counter()
correct = sum(
    pred == truth
    for pred, truth in zip(
        predictions,
        ground_truths
    )
)
exact_match = (
    correct / len(samples)
    if samples
    else 0
)
cer_score = cer(
    ground_truths,
    predictions
)
wer_score = wer(
    ground_truths,
    predictions
)
total_time_s = (end_total - start_total)
#Thời gian trung bình để xử lý một mẫu ex: 2 ms/ảnh
avg_e2e_ms = (
    total_time_s
    / len(samples)
    * 1000
)
#Số lượng mẫu mà hệ thống có thể xử lý được trong một giây
throughput_e2e = (
    len(samples)
    / total_time_s
)
params_info = count_parameters(model)
model_size_mb = file_size(path_model)
example_input = torch.randn(
    1,
    3,
    32,
    256
).to(device)
flops_info = get_flops(model,example_input)
latency_info = benchmark_latency(model, example_input, device)
memory_info = get_memory_usage()
result = {
    "model": "VietNameOCR",

    "device": str(device),

    "test_samples": len(samples),

    # OCR quality
    "exact_match": exact_match,
    "CER": cer_score,
    "WER": wer_score,
    # End-to-end
    "e2e_avg_latency_ms": avg_e2e_ms,
    "e2e_throughput_img_s": throughput_e2e,

    # Model file
    "model_size_MB": model_size_mb,

    # Complexity
    **params_info,
    **flops_info,

    # Pure forward latency
    **latency_info,

    # Memory
    **memory_info,
}
print(f"Device        : {device}")
print(f"Samples       : {len(samples)}")

print("\n--- OCR Metrics ---")
print(f"Exact Match   : {exact_match:.4f}")
print(f"CER           : {cer_score:.4f}")
print(f"WER           : {wer_score:.4f}")

print("\n--- End-to-End ---")
print(
    f"Avg latency   : "
    f"{avg_e2e_ms:.3f} ms/image"
)

print(
    f"Throughput    : "
    f"{throughput_e2e:.2f} img/s"
)

print("\n--- Model Info ---")

for key, value in params_info.items():
    print(f"{key}: {value}")

print(
    f"Model size    : "
    f"{model_size_mb:.2f} MB"
)

print("\n--- FLOPs / MACs ---")

for key, value in flops_info.items():
    print(f"{key}: {value}")

print("\n--- Pure Forward Latency ---")

for key, value in latency_info.items():
    print(f"{key}: {value}")

print("\n--- Memory ---")

for key, value in memory_info.items():
    print(f"{key}: {value}")
with open(
    output_path,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        result,
        f,
        indent=4,
        ensure_ascii=False
    )