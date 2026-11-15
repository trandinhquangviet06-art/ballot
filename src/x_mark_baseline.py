import json
import time
from pathlib import Path
from turtle import speed
import torch
from ultralytics import YOLO
from benchmark import (
    count_parameters,
    file_size,
    benchmark_latency,
    get_memory_usage,
    get_flops,
)
root_dir = Path(__file__).parent.parent
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)
path_model = (root_dir/ "models"/ "x_mark" /"best.pt")
data_yaml = (root_dir/ "X"/ "data.yaml")
output_path = (root_dir/ "outputs"/ "xmark_yolo_baseline.json")
output_path.parent.mkdir(parents=True,exist_ok=True)
yolo = YOLO(str(path_model))
model = yolo.model
model.to(device)
model.eval()
if device.type == "cuda":
    torch.cuda.reset_peak_memory_stats()
start_total = time.perf_counter()
metrics = yolo.val(
    data=str(data_yaml),
    split="test",
    imgsz=640,
    batch=1,
    device=0 if device.type == "cuda" else "cpu",
    verbose=True,
)
if device.type == "cuda":
    torch.cuda.synchronize()
end_total = time.perf_counter()
precision = float(metrics.box.mp)
recall = float(metrics.box.mr)
f1 = float(metrics.box.f1.mean())
map50 = float(metrics.box.map50)
map50_95 = float(metrics.box.map)
params_info = count_parameters(model)
model_size_mb = file_size(path_model)
example_input = torch.randn(
    1,
    3,
    640,
    640
).to(device)
flops_info = get_flops(model, example_input)
latency_info = benchmark_latency(model, example_input, device)
memory_info = get_memory_usage()
speed = metrics.speed
preprocess_ms = float(speed.get("preprocess", 0))
inference_ms = float(speed.get("inference", 0))
postprocess_ms = float(speed.get("postprocess", 0))
e2e_latency_ms = (
    preprocess_ms
    + inference_ms
    + postprocess_ms
)
throughput = (1000 / e2e_latency_ms if e2e_latency_ms > 0 else 0)
total_validation_time = (end_total - start_total)
result = {
    "model": "YOLOv8s-XMark",

    "device": str(device),

    # Detection quality
    "precision": precision,
    "recall": recall,
    "mAP50": map50,
    "mAP50_95": map50_95,

    # YOLO E2E
    "preprocess_ms": preprocess_ms,
    "inference_ms": inference_ms,
    "postprocess_ms": postprocess_ms,

    "e2e_latency_ms": e2e_latency_ms,
    "e2e_throughput_img_s": throughput,

    "total_validation_time_s":
        total_validation_time,

    # Model
    "model_size_MB":
        model_size_mb,

    **params_info,
    **flops_info,
    **latency_info,
    **memory_info,
}
print(f"Device       : {device}")
print("\n--- Detection Metrics ---")
print(f"Precision    : {precision:.4f}")
print(f"Recall       : {recall:.4f}")
print(f"F1 Score     : {f1:.4f}")
print(f"mAP@50       : {map50:.4f}")
print(f"mAP@50:95    : {map50_95:.4f}")
print("\n--- Edge Performance ---")
print(
    f"Preprocess   : "
    f"{preprocess_ms:.3f} ms/image")
print(
    f"Inference    : "
    f"{inference_ms:.3f} ms/image"
)
print(
    f"Postprocess  : "
    f"{postprocess_ms:.3f} ms/image"
)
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
    print(
        f"{k}: {v}"
    )
print(
    f"Model size   : "
    f"{model_size_mb:.2f} MB"
)
print("\n--- FLOPs ---")
for k, v in flops_info.items():
    print(f"{k}: {v}")
print(
    "\n--- Forward latency ---"
)
for k, v in latency_info.items():
    print(f"{k}: {v}")
print("\n--- Memory ---")
for k, v in memory_info.items():
    print(f"{k}: {v}")
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(result, f, indent=4, ensure_ascii=False)
print(f"\nSaved to: {output_path}")
