"""
evaluate_real_world.py — True Real-World Benchmark on Unaugmented 4K Photos

Evaluates YOLO models directly on the 16 original uncropped real photos with ground truth
annotations, computing IoU-based True Positives, False Positives, False Negatives,
Precision, Recall, and F1 per class (scratch, chip, crack).
"""

import argparse
import glob
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
REAL_IMG_DIR = ROOT.parent / "raw_photos" / "original_uncropped_backup"

CLASS_MAP = {
    0: "scratch",
    1: "chip",
    2: "crack",
}


def box_iou(b1, b2):
    """Compute IoU between [x1, y1, x2, y2] and [x1, y1, x2, y2]."""
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2])
    y2 = min(b1[3], b2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    union = a1 + a2 - inter
    return inter / union if union > 0 else 0.0


def load_ground_truth(txt_path: Path, img_w: int, img_h: int) -> List[Tuple[int, List[float]]]:
    """Loads ground truth boxes from YOLO format .txt, filtering to classes 0, 1, 2."""
    boxes = []
    if not txt_path.exists():
        return boxes
    with open(txt_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            cls_id = int(parts[0])
            if cls_id not in CLASS_MAP:
                continue  # skip legacy stain (3) or others
            xc, yc, w, h = map(float, parts[1:5])
            x1 = (xc - w / 2) * img_w
            y1 = (yc - h / 2) * img_h
            x2 = (xc + w / 2) * img_w
            y2 = (yc + h / 2) * img_h
            boxes.append((cls_id, [x1, y1, x2, y2]))
    return boxes


def predict_tiled(
    model: YOLO,
    img: np.ndarray,
    conf_map: Dict[int, float],
    min_chip_size: int = 0,
    tile_size: int = 1024,
    overlap: int = 250,
    iou_thresh: float = 0.35,
    contain_thresh: float = 0.65,
):
    """Patch-based inference for high-res images with per-class confidence."""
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

                # Apply per-class confidence threshold
                if sc < conf_map.get(cl, min_conf):
                    continue

                # Apply chip size constraint (eliminate single-pixel anomalies)
                if cl == 1 and min_chip_size > 0:
                    if max(bw, bh) < min_chip_size or min(bw, bh) < 8:
                        continue

                all_boxes.append([tx1 + x0, ty1 + y0, tx2 + x0, ty2 + y0])
                all_scores.append(sc)
                all_clss.append(cl)

    if not all_boxes:
        return [], [], []

    from torchvision.ops import nms

    keep = []
    for c in set(all_clss):
        idxs = [i for i, cl in enumerate(all_clss) if cl == c]
        boxes_t = torch.tensor([all_boxes[i] for i in idxs], dtype=torch.float32)
        scores_t = torch.tensor([all_scores[i] for i in idxs], dtype=torch.float32)
        kept_local = nms(boxes_t, scores_t, iou_thresh).tolist()
        kept_idxs = [idxs[k] for k in kept_local]

        for i in kept_idxs:
            bi = all_boxes[i]
            ai = max(1e-5, (bi[2] - bi[0]) * (bi[3] - bi[1]))
            suppressed = False
            for j in kept_idxs:
                if i == j or all_scores[j] < all_scores[i]:
                    continue
                bj = all_boxes[j]
                ix1, iy1 = max(bi[0], bj[0]), max(bi[1], bj[1])
                ix2, iy2 = min(bi[2], bj[2]), min(bi[3], bj[3])
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                if inter / ai >= contain_thresh:
                    suppressed = True
                    break
            if not suppressed:
                keep.append(i)

    return [all_boxes[k] for k in keep], [all_scores[k] for k in keep], [all_clss[k] for k in keep]


def evaluate_checkpoint(
    weights_path: Path,
    conf_map: Optional[Dict[int, float]] = None,
    min_chip_size: int = 0,
    iou_thresh: float = 0.25,
    use_tiled: bool = True,
):
    if not weights_path.exists():
        alt_path = ROOT / weights_path
        if alt_path.exists():
            weights_path = alt_path
        else:
            print(f"[ERROR] Weights file not found at: {weights_path}")
            return

    if conf_map is None:
        conf_map = {0: 0.35, 1: 0.35, 2: 0.35}

    print("=" * 80)
    print(f" BENCHMARKING: {weights_path.name}")
    print(f" Full Path   : {weights_path}")
    print(f" Mode        : {'Tiled 1024px Patches' if use_tiled else 'Full-Frame 1024px'}")
    print(f" Thresholds  : Scratch={conf_map.get(0, 0.35):.2f} | Chip={conf_map.get(1, 0.35):.2f} (min {min_chip_size}px) | Crack={conf_map.get(2, 0.35):.2f}")
    print(f" Match IoU   : {iou_thresh:.2f}")
    print("=" * 80)

    model = YOLO(str(weights_path))
    img_files = sorted(REAL_IMG_DIR.glob("*.jpg"))

    if not img_files:
        print(f"[ERROR] No real test photos found in {REAL_IMG_DIR}")
        return

    stats = {c: {"tp": 0, "fp": 0, "fn": 0, "gt_total": 0} for c in CLASS_MAP}

    for img_path in img_files:
        txt_path = img_path.with_suffix(".txt")
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        gt_boxes = load_ground_truth(txt_path, w, h)

        for c, _ in gt_boxes:
            stats[c]["gt_total"] += 1

        if use_tiled:
            pred_boxes, pred_scores, pred_clss = predict_tiled(
                model,
                img,
                conf_map=conf_map,
                min_chip_size=min_chip_size,
                tile_size=1024,
                overlap=250,
            )
        else:
            min_c = min(conf_map.values())
            res = model.predict(img, imgsz=1024, conf=min_c, verbose=False)[0]
            pred_boxes, pred_scores, pred_clss = [], [], []
            for b in res.boxes:
                cl = int(b.cls[0])
                sc = float(b.conf[0])
                if sc >= conf_map.get(cl, min_c):
                    pred_boxes.append(b.xyxy[0].tolist())
                    pred_scores.append(sc)
                    pred_clss.append(cl)

        # Match predictions to GT per class
        for c in CLASS_MAP:
            class_gt = [b for (cls_id, b) in gt_boxes if cls_id == c]
            class_pred = [b for (cls_id, b) in zip(pred_clss, pred_boxes) if cls_id == c]

            gt_matched = [False] * len(class_gt)
            for pb in class_pred:
                best_iou = 0.0
                best_idx = -1
                for idx, gb in enumerate(class_gt):
                    if not gt_matched[idx]:
                        iou = box_iou(pb, gb)
                        if iou > best_iou:
                            best_iou = iou
                            best_idx = idx

                if best_iou >= iou_thresh and best_idx >= 0:
                    stats[c]["tp"] += 1
                    gt_matched[best_idx] = True
                else:
                    stats[c]["fp"] += 1

            stats[c]["fn"] += sum(1 for m in gt_matched if not m)

    # Output summary
    print(f"\n{'Class':<12} {'GT Count':<10} {'TP':<8} {'FP':<8} {'FN':<8} {'Precision':<12} {'Recall':<12} {'F1-Score':<10}")
    print("-" * 80)
    total_tp = total_fp = total_fn = total_gt = 0
    for c in sorted(CLASS_MAP.keys()):
        tp = stats[c]["tp"]
        fp = stats[c]["fp"]
        fn = stats[c]["fn"]
        gt = stats[c]["gt_total"]
        total_tp += tp
        total_fp += fp
        total_fn += fn
        total_gt += gt

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0

        print(f"{CLASS_MAP[c]:<12} {gt:<10} {tp:<8} {fp:<8} {fn:<8} {prec*100:>6.1f}%       {rec*100:>6.1f}%       {f1:>6.3f}")

    print("-" * 80)
    tot_prec = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    tot_rec = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    tot_f1 = (2 * tot_prec * tot_rec) / (tot_prec + tot_rec) if (tot_prec + tot_rec) > 0 else 0.0
    print(f"{'OVERALL':<12} {total_gt:<10} {total_tp:<8} {total_fp:<8} {total_fn:<8} {tot_prec*100:>6.1f}%       {tot_rec*100:>6.1f}%       {tot_f1:>6.3f}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate surface defect detection model on unaugmented 4K photos")
    parser.add_argument("--weights", type=str, default="runs/defect_opt_iter2/weights/best.pt")
    parser.add_argument("--conf", type=float, default=0.35, help="Global confidence threshold (default: 0.35)")
    parser.add_argument("--calibrated", action="store_true", help="Use calibrated per-class thresholds")
    parser.add_argument("--scratch-conf", type=float, default=None, help="Scratch confidence threshold")
    parser.add_argument("--chip-conf", type=float, default=None, help="Chip confidence threshold")
    parser.add_argument("--crack-conf", type=float, default=None, help="Crack confidence threshold")
    parser.add_argument("--min-chip-size", type=int, default=0, help="Min chip size in px (default: 0)")
    parser.add_argument("--iou", type=float, default=0.25, help="IoU match threshold (default: 0.25)")
    parser.add_argument("--tiled", action="store_true", default=True, help="Use tiled sliding-window inference")
    parser.add_argument("--no-tiled", dest="tiled", action="store_false", help="Disable tiled inference")
    args = parser.parse_args()

    # Determine thresholds
    if args.calibrated:
        conf_map = {
            0: args.scratch_conf if args.scratch_conf is not None else 0.35,
            1: args.chip_conf if args.chip_conf is not None else 0.60,
            2: args.crack_conf if args.crack_conf is not None else 0.50,
        }
    else:
        conf_map = {
            0: args.scratch_conf if args.scratch_conf is not None else args.conf,
            1: args.chip_conf if args.chip_conf is not None else args.conf,
            2: args.crack_conf if args.crack_conf is not None else args.conf,
        }

    weights_file = Path(args.weights)
    evaluate_checkpoint(
        weights_file,
        conf_map=conf_map,
        min_chip_size=args.min_chip_size,
        iou_thresh=args.iou,
        use_tiled=args.tiled,
    )
