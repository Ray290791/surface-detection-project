"""
auto_annotate.py — AI-Assisted Defect Labeling for New Physical Photo Batches

Accelerates annotation for newly captured phone photos (e.g., the 5 PM photo batch):
  1. Runs high-resolution tiled inference (1024px) over new photos using the best trained model.
  2. Generates candidate YOLO-format annotation (.txt) files.
  3. Generates visual preview images with labeled bounding boxes so you can quickly inspect
     and verify them without manual clicking.
  4. Automatically integrates verified annotations into your training pipeline.

Usage:
    # 1. Place new phone photos into raw_photos/new_captures/
    # 2. Run auto-annotation:
    python scripts/auto_annotate.py --source ../raw_photos/new_captures

    # Custom model weights or confidence threshold:
    python scripts/auto_annotate.py --source ../raw_photos/new_captures --weights runs/defect_opt_iter2/weights/best.pt
"""

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WEIGHTS = ROOT / "runs" / "defect_opt_iter2" / "weights" / "best.pt"

CLASS_MAP = {
    0: "scratch",
    1: "chip",
    2: "crack",
}

CLASS_COLORS = {
    0: (0, 215, 255),  # Yellow for Scratch
    1: (255, 128, 0),  # Blue for Chip
    2: (0, 0, 255),    # Red for Crack
}


def predict_tiled(
    model: YOLO,
    img: np.ndarray,
    conf_map: Dict[int, float],
    min_chip_size: int = 20,
    tile_size: int = 1024,
    overlap: int = 250,
    iou_thresh: float = 0.40,
) -> Tuple[List[List[float]], List[float], List[int]]:
    """Runs high-resolution sliding-window patch inference across 4K captures."""
    h, w = img.shape[:2]
    step = max(100, tile_size - overlap)
    all_boxes, all_scores, all_clss = [], [], []

    min_conf = min(conf_map.values())

    y_starts = list(range(0, max(1, h - tile_size + 1), step))
    if y_starts[-1] + tile_size < h:
        y_starts.append(h - tile_size)
    x_starts = list(range(0, max(1, w - tile_size + 1), step))
    if x_starts[-1] + tile_size < w:
        x_starts.append(w - tile_size)

    for y0 in y_starts:
        for x0 in x_starts:
            tile = img[y0 : y0 + tile_size, x0 : x0 + tile_size]
            results = model.predict(tile, conf=min_conf, verbose=False)[0]
            for b in results.boxes:
                cl = int(b.cls[0])
                sc = float(b.conf[0])
                tx1, ty1, tx2, ty2 = b.xyxy[0].tolist()
                bw = tx2 - tx1
                bh = ty2 - ty1

                if sc < conf_map.get(cl, min_conf):
                    continue

                if cl == 1 and min_chip_size > 0:
                    if max(bw, bh) < min_chip_size or min(bw, bh) < 8:
                        continue

                all_boxes.append([tx1 + x0, ty1 + y0, tx2 + x0, ty2 + y0])
                all_scores.append(sc)
                all_clss.append(cl)

    if not all_boxes:
        return [], [], []

    from torchvision.ops import nms
    boxes_t = torch.tensor(all_boxes, dtype=torch.float32)
    scores_t = torch.tensor(all_scores, dtype=torch.float32)
    keep = nms(boxes_t, scores_t, iou_thresh).tolist()

    return [all_boxes[k] for k in keep], [all_scores[k] for k in keep], [all_clss[k] for k in keep]


def main():
    parser = argparse.ArgumentParser(description="Auto-annotate new defect photos using trained YOLOv8 model")
    parser.add_argument("--source", type=str, required=True, help="Path to folder containing new photos")
    parser.add_argument("--weights", type=str, default=str(DEFAULT_WEIGHTS), help="Model weights path")
    parser.add_argument("--conf", type=float, default=None, help="Global confidence threshold (overrides per-class)")
    parser.add_argument("--scratch-conf", type=float, default=0.35, help="Scratch confidence (default: 0.35)")
    parser.add_argument("--chip-conf", type=float, default=0.55, help="Chip confidence (default: 0.55)")
    parser.add_argument("--crack-conf", type=float, default=0.45, help="Crack confidence (default: 0.45)")
    parser.add_argument("--min-chip-size", type=int, default=20, help="Min chip size in px (default: 20)")
    parser.add_argument("--tile-size", type=int, default=1024, help="Tile resolution for patch inference")
    parser.add_argument("--overlap", type=int, default=250, help="Tile overlap in pixels")
    args = parser.parse_args()

    src_dir = Path(args.source).resolve()
    if not src_dir.exists():
        print(f"[ERROR] Source directory does not exist: {src_dir}")
        return

    weights_file = Path(args.weights)
    if not weights_file.exists():
        alt_w = ROOT / args.weights
        if alt_w.exists():
            weights_file = alt_w
        else:
            print(f"[ERROR] Model weights not found at: {weights_file}")
            return

    if args.conf is not None:
        conf_map = {0: args.conf, 1: args.conf, 2: args.conf}
    else:
        conf_map = {0: args.scratch_conf, 1: args.chip_conf, 2: args.crack_conf}

    img_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    images = sorted([f for f in src_dir.iterdir() if f.suffix.lower() in img_extensions and not f.name.startswith("preview_")])

    if not images:
        print(f"[INFO] No images found in {src_dir}. Place your new photos there and run again!")
        return

    print("=" * 80)
    print(" AI-ASSISTED AUTO-ANNOTATION PIPELINE")
    print(f" Source Directory    : {src_dir}")
    print(f" Total Images Found  : {len(images)}")
    print(f" Model Weights       : {weights_file.name}")
    print(f" Confidence Filter   : Scratch={conf_map[0]:.2f} | Chip={conf_map[1]:.2f} (min {args.min_chip_size}px) | Crack={conf_map[2]:.2f}")
    print("=" * 80 + "\n")

    model = YOLO(str(weights_file))
    preview_dir = src_dir / "annotation_previews"
    preview_dir.mkdir(exist_ok=True)

    total_annotated_boxes = {0: 0, 1: 0, 2: 0}

    for img_path in images:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]

        boxes, scores, clss = predict_tiled(
            model,
            img,
            conf_map=conf_map,
            min_chip_size=args.min_chip_size,
            tile_size=args.tile_size,
            overlap=args.overlap,
        )

        txt_path = img_path.with_suffix(".txt")
        preview_img = img.copy()

        with open(txt_path, "w") as f:
            for b, s, c in zip(boxes, scores, clss):
                x1, y1, x2, y2 = b
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                bw = x2 - x1
                bh = y2 - y1
                if bw < 5 or bh < 5:
                    continue

                xc = (x1 + x2) / 2.0 / w
                yc = (y1 + y2) / 2.0 / h
                norm_w = bw / w
                norm_h = bh / h

                f.write(f"{c} {xc:.6f} {yc:.6f} {norm_w:.6f} {norm_h:.6f}\n")
                total_annotated_boxes[c] = total_annotated_boxes.get(c, 0) + 1

                color = CLASS_COLORS.get(c, (0, 255, 0))
                c_name = CLASS_MAP.get(c, f"class_{c}")
                cv2.rectangle(preview_img, (int(x1), int(y1)), (int(x2), int(y2)), color, 3)
                label_txt = f"{c_name.upper()} {s:.1%}"
                cv2.putText(
                    preview_img,
                    label_txt,
                    (int(x1), max(30, int(y1) - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    color,
                    2,
                    cv2.LINE_AA,
                )

        preview_h = 1600
        preview_w = int(w * (preview_h / h))
        small_preview = cv2.resize(preview_img, (preview_w, preview_h), interpolation=cv2.INTER_AREA)
        preview_out = preview_dir / f"preview_{img_path.name}"
        cv2.imwrite(str(preview_out), small_preview)

        print(f"Processed: {img_path.name:<25} -> {len(boxes)} defects detected | Labels: {txt_path.name}")

    print("\n" + "=" * 80)
    print(" Auto-Annotation Complete!")
    print(f"   Scratch candidates : {total_annotated_boxes.get(0, 0)}")
    print(f"   Chip candidates    : {total_annotated_boxes.get(1, 0)}")
    print(f"   Crack candidates   : {total_annotated_boxes.get(2, 0)}")
    print(f" Visual inspection previews saved to: {preview_dir}")
    print("=" * 80)
    print("\nNext step: Inspect the images in 'annotation_previews'. Once satisfied,")
    print("run 'python scripts/ingest_new_photos.py' to incorporate them into your training dataset!\n")


if __name__ == "__main__":
    main()
