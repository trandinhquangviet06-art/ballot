"""Entry point: frozen baseline -> joint train -> selected checkpoint evaluation."""
from datetime import datetime
from pathlib import Path
import multiprocessing
import torch
from .config import make_parser, settings_from_args
from .checkpoints import (build_model, load_weights, save_checkpoint, save_json,
                          seed_everything, select_device)
from .data import build_loaders
from .losses import OCRCodec
from .engine import JointEngine
from .metrics import show_metrics
from .reporting import compare_metrics, measure_efficiency


def evaluate_all(engine, description):
    results = {}
    for split in ("train", "val", "test"):
        results[split] = engine.evaluate_split(split, f"{description} / {split}")
        show_metrics(f"{description} / {split.upper()}", results[split], detailed=True)
    return results


def run(settings, benchmark=False):
    settings.validate()
    device = select_device(settings.device)
    seed_everything(settings.seed)
    model, ocr_config = build_model(settings, device, settings.frozen_checkpoint)
    codec = OCRCodec(ocr_config["vocab"])
    train_loaders, eval_loaders = build_loaders(settings, ocr_config, codec, device)
    engine = JointEngine(model, codec, train_loaders, eval_loaders, device, settings)

    run_dir = settings.output_root / ("joint_fullshare_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    run_dir.mkdir(parents=True, exist_ok=False)
    save_json(run_dir / "settings.json", settings.to_dict())
    save_json(run_dir / "ocr_config.json", ocr_config)
    print("Output:", run_dir)

    # Same as notebook: evaluate all splits before changing any parameter.
    before = evaluate_all(engine, "BEFORE JOINT")
    save_json(run_dir / "before_joint_metrics.json", before)

    model.freeze_ocr(False)
    model.train()
    assert all(p.requires_grad for p in model.ocr.parameters())
    engine.optimizer = torch.optim.AdamW([
        {"params": model.ocr.parameters(), "lr": settings.lr_ocr},
        {"params": model.strike_head.parameters(), "lr": settings.lr_strike},
    ], weight_decay=settings.weight_decay)

    baseline_em = before["val"]["ocr"]["EM"]
    baseline_cer = before["val"]["ocr"]["CER"]
    minimum_em = baseline_em - settings.max_ocr_em_drop_pp / 100
    best_path, last_path = run_dir / "best_joint.pt", run_dir / "last_joint.pt"
    best_key, best_epoch = None, None
    history = []

    for epoch in range(1, settings.epochs + 1):
        train_metrics = engine.train_one_epoch(epoch)
        val_metrics = engine.evaluate_split("val", f"Epoch {epoch} / validation")
        current_em = val_metrics["ocr"]["EM"]
        current_cer = val_metrics["ocr"]["CER"]
        ocr_ok = current_em >= minimum_em
        if settings.max_ocr_cer_rise_pp is not None:
            ocr_ok = ocr_ok and current_cer <= baseline_cer + settings.max_ocr_cer_rise_pp / 100

        show_metrics(f"EPOCH {epoch} / TRAIN BATCHES", train_metrics)
        show_metrics(f"EPOCH {epoch} / VALIDATION", val_metrics)
        print(f"OCR EM delta: {(current_em - baseline_em) * 100:+.4f} pp")
        print(f"OCR CER delta: {(current_cer - baseline_cer) * 100:+.4f} pp")
        print("Dat dieu kien giu OCR:", ocr_ok)

        key = (val_metrics["strike"]["F1_macro"], -current_cer, current_em)
        if ocr_ok and (best_key is None or key > best_key):
            best_key, best_epoch = key, epoch
            save_checkpoint(best_path, model, epoch, val_metrics, ocr_config, settings)
            print("Saved best_joint.pt, epoch", epoch)
        save_checkpoint(last_path, model, epoch, val_metrics, ocr_config, settings)
        history.append({"epoch": epoch, "train_seen": train_metrics,
                        "validation": val_metrics, "ocr_constraint_passed": bool(ocr_ok)})
        save_json(run_dir / "history.json", history)

    if best_epoch is not None:
        selected_path, status = best_path, "accepted_by_validation"
    else:
        selected_path, status = last_path, "diagnostic_only_ocr_constraint_failed"
        print("Khong checkpoint nao dat dieu kien OCR; eval epoch cuoi de phan tich.")
    checkpoint = load_weights(model, selected_path)
    model.eval()
    after = evaluate_all(engine, "AFTER JOINT")
    save_json(run_dir / "after_joint_metrics.json", after)
    comparison = compare_metrics(before, after)
    save_json(run_dir / "comparison.json", {
        "frozen_checkpoint": str(settings.frozen_checkpoint),
        "joint_checkpoint": str(selected_path),
        "selected_epoch": checkpoint["epoch"], "status": status,
        "max_ocr_em_drop_pp": settings.max_ocr_em_drop_pp,
        "max_ocr_cer_rise_pp": settings.max_ocr_cer_rise_pp,
        "results": comparison,
    })
    if benchmark:
        efficiency = measure_efficiency(model, ocr_config, device, run_dir)
        save_json(run_dir / "efficiency.json", efficiency)
    print("Ket qua duoc luu tai:", run_dir)
    return run_dir


def main():
    parser = make_parser("Train full-sharing OCR + Strike, giu logic notebook Kaggle")
    args = parser.parse_args()
    run(settings_from_args(args), benchmark=args.benchmark)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
