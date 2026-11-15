"""Compare before/after quality and measure both heads in the same forward."""
from copy import deepcopy
import torch
from .benchmark import count_parameters, file_size, get_flops, benchmark_latency, get_memory_usage


def compare_metrics(before, after):
    comparison = {}
    fields = (
        ("Strike accuracy", "strike", "accuracy"),
        ("Strike macro-F1", "strike", "F1_macro"),
        ("OCR EM", "ocr", "EM"), ("OCR CER", "ocr", "CER"),
        ("OCR WER", "ocr", "WER"), ("OCR raw EM", "ocr", "raw_EM"),
        ("OCR raw CER", "ocr", "raw_CER"),
    )
    for split in before:
        comparison[split] = {}
        print(f"\n{split.upper()}: FROZEN (%) -> JOINT (%) | DELTA (pp)")
        for name, task, key in fields:
            old, new = before[split][task][key], after[split][task][key]
            delta = (new - old) * 100
            comparison[split][name] = {"frozen": old, "joint": new, "delta_percentage_points": delta}
            print(f"{name:<22} {old * 100:>9.4f} -> {new * 100:>9.4f} | {delta:>+9.4f}")
    return comparison


def measure_efficiency(model, config, device, output_dir):
    model.eval()
    example = torch.randn(1, 3, int(config["train"]["image_height"]),
                          int(config["train"]["image_width"]), device=device)
    weights_path = output_dir / "selected_weights.pth"
    torch.save({key: value.detach().cpu() for key, value in model.state_dict().items()}, weights_path)
    # THOP can install profiling hooks/buffers. Isolate them from the live model.
    profile_model = deepcopy(model)
    with torch.no_grad():
        flops = get_flops(profile_model, example)
    del profile_model
    latency = benchmark_latency(model, example, device)
    return {
        **count_parameters(model), **flops, **latency,
        "weights_size_MiB": file_size(weights_path),
        "device": str(device), "dtype": str(next(model.parameters()).dtype),
        "input_shape": list(example.shape),
        "memory_snapshot": get_memory_usage(),
        "notes": [
            "THOP estimates; functional attention may be omitted; FLOPs approximately 2 MACs.",
            "Latency covers both heads, batch=1; excludes preprocessing, image IO and decoding.",
            "Memory is a process snapshot; GPU peak is session-wide, not isolated inference memory.",
        ],
    }


def efficiency_savings(independent, candidate):
    fields = ("params_total", "MACs_G", "FLOPs_G_approx", "weights_size_MiB", "latency_mean_ms")
    result = {}
    for key in fields:
        old, new = independent.get(key), candidate.get(key)
        result[key + "_saving_pct"] = (
            None if old is None or new is None or old <= 0 else (old - new) / old * 100
        )
    return result
