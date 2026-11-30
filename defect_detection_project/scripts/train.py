"""
train.py — High-Accuracy YOLOv8 Surface Defect Detection Training

Optimized for NVIDIA RTX GPUs (RTX 30/40/50-series) and high-RAM workstations,
with automatic fallback to CPU.

Key Accuracy Enhancements for ~95% Detection Reliability:
  1. High-Resolution Processing (imgsz=1024):
     Preserves hairline scratches, micro-cracks, and small chipped notches that
     are lost at 640px.
  2. Larger Representational Capacity (yolov8s.pt or yolov8m.pt):
     Higher parameter capacity to reliably differentiate stains from tile shadows
     and cracks from glaze patterns.
  3. Cosine Learning Rate Schedule (cos_lr=True):
     Smooth learning rate decay down to 1% of lr0 for fine-grained convergence.
  4. Late Mosaic Suppression (close_mosaic=15):
     Disables collage augmentation in final 15 epochs so model trains on pristine
     tile edge geometry.
  5. High-Speed RAM Caching (cache='ram'):
     Loads entire dataset into RAM for 100% GPU utilization with zero disk I/O lag.

Usage:
    # 1-Click High-Accuracy Training on RTX GPU (recommended):
    python scripts/train.py

    # Or specify Medium model for maximum capacity:
    python scripts/train.py --model yolov8m.pt --epochs 150 --imgsz 1024

    # Fast sanity-check run:
    python scripts/train.py --preset fast
"""

import argparse
from pathlib import Path

import torch
import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent


def build_resolved_data_yaml() -> Path:
    """Ultralytics resolves a relative `path:` in data.yaml against its own
    global settings folder, not against data.yaml's own location — which
    breaks custom projects. Fix: compute path dynamically from ROOT and write
    data_resolved.yaml on the current machine."""
    original = ROOT / "data.yaml"
    with open(original, "r") as f:
        cfg = yaml.safe_load(f)

    cfg["path"] = str((ROOT / "dataset").resolve())

    resolved = ROOT / "data_resolved.yaml"
    with open(resolved, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return resolved


def detect_device_and_config(args):
    has_cuda = torch.cuda.is_available()

    if args.device is not None:
        device = args.device
    elif has_cuda:
        device = 0
    else:
        device = "cpu"

    vram_gb = 0.0
    print("\n" + "=" * 70)
    if has_cuda and device != "cpu":
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        cuda_ver = torch.version.cuda
        print(f" [NVIDIA GPU ACCELERATION ACTIVE]")
        print(f" Device        : {gpu_name}")
        print(f" VRAM          : {vram_gb:.2f} GB")
        print(f" CUDA Version  : {cuda_ver}")
        print(f" PyTorch Build : {torch.__version__}")
        print(f" Tensor Cores  : FP16 AMP (Automatic Mixed Precision) ENABLED")
    else:
        print(" [RUNNING ON CPU]")
        print(f" PyTorch Build : {torch.__version__}")
        if not has_cuda:
            print("\n [ATTENTION]: CUDA was not detected in this Python environment.")
            print(" To enable your RTX GPU, install the CUDA PyTorch wheel:")
            print("\n   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124\n")
    print("=" * 70 + "\n")

    # Smart defaults tuned for hardware and high accuracy
    if args.preset == "fast":
        if args.epochs is None: args.epochs = 50
        if args.imgsz is None: args.imgsz = 640
        if args.batch is None: args.batch = 32 if (has_cuda and device != "cpu") else 16
        if args.model is None: args.model = "yolov8n.pt"
    else:  # high_accuracy (default)
        if args.epochs is None: args.epochs = 150
        if args.imgsz is None: args.imgsz = 1024 if (has_cuda and device != "cpu") else 640
        if args.model is None:
            # Pick Medium if available, else Small
            if (ROOT / "yolov8m.pt").exists() and vram_gb >= 10.0:
                args.model = "yolov8m.pt"
            elif (ROOT / "yolov8s.pt").exists():
                args.model = "yolov8s.pt"
            else:
                args.model = "yolov8s.pt"

        if args.batch is None:
            if has_cuda and device != "cpu":
                if args.imgsz >= 1024:
                    # 1024px requires ~4x the memory per sample vs 640px.
                    # Batch 8 on yolov8m uses ~10-11 GB VRAM, safely staying within 16GB cards.
                    if args.model and "yolov8m" in args.model:
                     
                        args.batch = 8
                    elif vram_gb >= 24.0:
                        args.batch = 16
                    elif vram_gb >= 12.0:
                        args.batch = 8
                    else:
                        args.batch = 4
                else:
                    if vram_gb >= 15.0:
                        args.batch = 32
                    elif vram_gb >= 10.0:
                        args.batch = 16
                    else:
                        args.batch = 8
            else:
                args.batch = 8

    if args.workers is None:
        args.workers = 4 if (has_cuda and device != "cpu") else 0

    return device


def main():
    parser = argparse.ArgumentParser(description="Train YOLOv8 Surface Defect Model (RTX GPU High-Accuracy)")
    parser.add_argument(
        "--preset",
        type=str,
        choices=["high_accuracy", "fast"],
        default="high_accuracy",
        help="Training preset: 'high_accuracy' (1024px, 150 epochs, yolov8s/m) or 'fast' (640px, 50 epochs)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model checkpoint: yolov8s.pt (Small) or yolov8m.pt (Medium)",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Epoch count (default: 150 for high_accuracy)")
    parser.add_argument(
        "--imgsz",
        type=int,
        default=None,
        help="Resolution: 1024 (recommended for fine defects on RTX) or 640 (default: auto)",
    )
    parser.add_argument("--batch", type=int, default=None, help="Batch size (default: auto based on VRAM)")
    parser.add_argument("--workers", type=int, default=None, help="Dataloader workers (default: 8 on GPU)")
    parser.add_argument(
        "--patience",
        type=int,
        default=40,
        help="Early stopping patience without validation mAP improvement (default: 40)",
    )
    parser.add_argument("--device", type=str, default=None, help="Device ('0', 'cpu', default: auto)")
    parser.add_argument("--lr0", type=float, default=None, help="Initial learning rate (default: 0.0005 for pretrained / 0.0008 from scratch)")
    parser.add_argument("--lrf", type=float, default=0.01, help="Final learning rate fraction (default: 0.01)")
    parser.add_argument("--cls", type=float, default=1.2, help="Classification loss gain (default: 1.2)")
    parser.add_argument("--name", type=str, default="defect_opt_iter7", help="Run name in runs directory")
    parser.add_argument("--freeze", type=int, default=None,
                        help="Freeze first N backbone layers (e.g. 10 freezes backbone, fine-tunes head only)")
    args = parser.parse_args()

    device = detect_device_and_config(args)
    resolved_data_yaml = build_resolved_data_yaml()

    print(f"Configuration Summary:")
    print(f"  Preset       : {args.preset}")
    print(f"  Model        : {args.model}")
    print(f"  Epochs       : {args.epochs}")
    print(f"  Resolution   : {args.imgsz}x{args.imgsz}")
    print(f"  Batch Size   : {args.batch}")
    print(f"  Workers      : {args.workers}")
    print(f"  Patience     : {args.patience}")
    print(f"  Freeze Layers: {args.freeze if args.freeze is not None else 'None (train all)'}")
    print(f"  Device       : {device}")
    print(f"  Dataset Config: {resolved_data_yaml}\n")

    model_path = str(ROOT / args.model) if (ROOT / args.model).exists() else args.model
    print(f"  Model File   : {model_path}\n")
    model = YOLO(model_path)

    results = model.train(
        data=str(resolved_data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=device,
        patience=args.patience,
        freeze=args.freeze,     # Freeze first N backbone layers (None = train all)

        # Memory & Speed Optimization
        cache="ram",       # Entire dataset cached in RAM for 0-latency dataloading
        amp=True,          # FP16 Tensor Cores active on RTX architecture

        # Learning Rate & Optimization for High Accuracy
        optimizer="AdamW",
        lr0=args.lr0 if args.lr0 is not None else (0.0005 if ("runs" in str(model_path) or "best" in str(model_path)) else 0.0008),
        lrf=args.lrf,          # Final learning rate fraction
        cls=args.cls,          # Stronger classification loss gain for defect separation
        cos_lr=True,       # Cosine learning rate schedule for peak convergence
        warmup_epochs=2.0 if ("runs" in str(model_path) or "best" in str(model_path)) else 3.0,
        close_mosaic=10,   # Disable mosaic in final 10 epochs for pristine edge details

        # Tuned Surface Defect Augmentations
        hsv_h=0.015,       # Subtle lighting variation
        hsv_s=0.5,
        hsv_v=0.4,
        degrees=15.0,      # Invariant to tile orientation
        translate=0.10,
        scale=0.4,         # Scale jitter
        shear=0.0,
        perspective=0.0,
        flipud=0.5,        # Defect reflection invariance
        fliplr=0.5,
        mosaic=0.9,        # 4-image collage during main learning phase
        mixup=0.15,        # Regularization
        copy_paste=0.25,   # Cross-image defect cut-paste

        project=str(ROOT / "runs"),
        name=args.name,
        exist_ok=True,
    )

    print("\n" + "=" * 70)
    print(" Training Complete! Evaluating Best Model on Validation Set...")
    print("=" * 70)

    val_metrics = model.val(project=str(ROOT / "runs"), name=f"{args.name}_val", exist_ok=True)
    print("\nValidation Metrics Summary:")
    print(f"  mAP@50     : {val_metrics.box.map50:.4f} ({val_metrics.box.map50*100:.1f}%)")
    print(f"  mAP@50-95  : {val_metrics.box.map:.4f} ({val_metrics.box.map*100:.1f}%)")
    print(f"  Precision  : {val_metrics.box.mp:.4f} ({val_metrics.box.mp*100:.1f}%)")
    print(f"  Recall     : {val_metrics.box.mr:.4f} ({val_metrics.box.mr*100:.1f}%)")

    best_pt_path = ROOT / "runs" / args.name / "weights" / "best.pt"
    print(f"\nBest model weights saved at: {best_pt_path}")


if __name__ == "__main__":
    main()
