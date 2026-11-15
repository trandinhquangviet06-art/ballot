"""Evaluate an existing full-sharing checkpoint without training."""
from datetime import datetime
from pathlib import Path
import multiprocessing
from .config import make_parser, settings_from_args
from .checkpoints import build_model, save_json, seed_everything, select_device
from .data import build_loaders
from .losses import OCRCodec
from .engine import JointEngine
from .metrics import show_metrics
from .reporting import measure_efficiency


def main():
    parser = make_parser("Eval checkpoint full-sharing tren train/val/test")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", choices=("train", "val", "test"), default=["test"])
    args = parser.parse_args()
    settings = settings_from_args(args)
    device = select_device(settings.device)
    seed_everything(settings.seed)
    model, config = build_model(settings, device, args.checkpoint)
    codec = OCRCodec(config["vocab"])
    _, eval_loaders = build_loaders(settings, config, codec, device, splits=args.splits, training=False)
    engine = JointEngine(model, codec, {}, eval_loaders, device, settings)
    run_dir = settings.output_root / ("eval_fullshare_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    run_dir.mkdir(parents=True, exist_ok=False)
    results = {}
    for split in args.splits:
        results[split] = engine.evaluate_split(split, f"Checkpoint / {split}")
        show_metrics(split.upper(), results[split], detailed=True)
    save_json(run_dir / "metrics.json", results)
    save_json(run_dir / "settings.json", {**settings.to_dict(), "checkpoint": str(args.checkpoint), "splits": args.splits})
    if args.benchmark:
        save_json(run_dir / "efficiency.json", measure_efficiency(model, config, device, run_dir))
    print("Ket qua duoc luu tai:", run_dir)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
