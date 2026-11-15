import os
import os
import time
import psutil
import numpy as np
import torch
from thop import profile
def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    return {
        "params_total": total,
        "params_trainable": trainable,
        "params_total_M": total / 1e6,
    }
def file_size(path):
    return os.path.getsize(path) / (1024 ** 2)
def benchmark_latency(
    model,
    example_input,
    device,
    warmup=30,
    runs=200,
):
    model.eval()

    example_input = example_input.to(device)

    # warmup cho khoi tao het 
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(example_input)

    if device.type == "cuda":
        torch.cuda.synchronize()

    times = []

    with torch.no_grad():
        for _ in range(runs):

            if device.type == "cuda":
                torch.cuda.synchronize()

            start = time.perf_counter()

            _ = model(example_input)

            if device.type == "cuda":
                torch.cuda.synchronize()

            end = time.perf_counter()

            times.append((end - start) * 1000)

    times = np.array(times)

    return {
        "latency_mean_ms": float(times.mean()),
        "latency_p50_ms": float(np.percentile(times, 50)), #50% cai chay< times
        "latency_p95_ms": float(np.percentile(times, 95)),
        "latency_p99_ms": float(np.percentile(times, 99)),
        "throughput_img_s": float(1000 / times.mean()),
    }
def get_memory_usage():
    process = psutil.Process(os.getpid())

    ram_mb = process.memory_info().rss / (1024 ** 2)

    result = {
        "process_ram_mb": ram_mb
    }

    if torch.cuda.is_available():
        result["gpu_allocated_mb"] = (
            torch.cuda.memory_allocated()
            / 1024 ** 2
        )

        result["gpu_peak_mb"] = (
            torch.cuda.max_memory_allocated()
            / 1024 ** 2
        )

    return result
# ham nay trả ve so luong FLOPs va MACs cua model. Mac la so luong phep nhan va cong, FLOPs la so luong phep tinh toan. FLOPs = 2 * MACs
def get_flops(model, example_input):
    try:
        from thop import profile

        model.eval()

        macs, params = profile(
            model,
            inputs=(example_input,),
            verbose=False
        )

        return {
            "MACs_G": macs / 1e9,
            "FLOPs_G_approx": 2 * macs / 1e9,
        }

    except Exception as e:
        return {
            "MACs_G": None,
            "FLOPs_G_approx": None,
            "flops_error": str(e),
        }
