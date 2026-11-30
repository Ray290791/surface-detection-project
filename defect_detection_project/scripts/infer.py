"""
infer.py — High-Performance Surface Defect Detection Inference

Supports:
  1. High-resolution Tiled (Patch-Based) Inference: Prevents small defects (chips,
     fine cracks, stains) from being blurred/lost when high-res (4K) camera images
     are downsampled.
  2. Standard Full-Frame Inference: For fast real-time preview or webcams.
  3. Video and Live Streams: Camera indices (e.g. 0) or RTSP/HTTP streams.

Usage:
    # High-accuracy tiled inference on a single image or folder (recommended for 4K phone/line photos):
    python infer.py --weights ../runs/defect_yolov8-6/weights/best.pt --source ../dataset/images/val --save

    # Standard fast inference on live camera feed:
    python infer.py --weights ../runs/defect_yolov8-6/weights/best.pt --source 0

    # Custom confidence threshold and tile settings:
    python infer.py --weights ../runs/defect_yolov8-6/weights/best.pt --source path/to/image.jpg --conf 0.15 --tile-size 1024 --overlap 200 --save
"""

import argparse
from datetime import datetime
from pathlib import Path
import time
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent

# Distinct colors per class for clear visualization (BGR format)
CLASS_COLORS = {
    "scratch": (0, 215, 255),    # Vibrant Yellow/Gold
    "chip": (255, 128, 0),       # Bright Blue
    "crack": (0, 0, 255),        # Red
    "stain": (180, 0, 255),      # Purple / Magenta
}
DEFAULT_COLOR = (0, 255, 0)      # Green


def apply_nms(
    boxes: List[List[float]],
    scores: List[float],
    clss: List[int],
    iou_thresh: float = 0.35,
    contain_thresh: float = 0.65,
) -> List[int]:
    """Applies per-class NMS and containment merging to eliminate partial-tile duplicates."""
    if not boxes:
        return []
    from torchvision.ops import nms

    keep_all = []
    for c in set(clss):
        idxs = [i for i, cl in enumerate(clss) if cl == c]
        boxes_t = torch.tensor([boxes[i] for i in idxs], dtype=torch.float32)
        scores_t = torch.tensor([scores[i] for i in idxs], dtype=torch.float32)
        kept_local = nms(boxes_t, scores_t, iou_thresh).tolist()
        kept_idxs = [idxs[k] for k in kept_local]

        for i in kept_idxs:
            bi = boxes[i]
            ai = max(1e-5, (bi[2] - bi[0]) * (bi[3] - bi[1]))
            suppressed = False
            for j in kept_idxs:
                if i == j or scores[j] < scores[i]:
                    continue
                bj = boxes[j]
                ix1, iy1 = max(bi[0], bj[0]), max(bi[1], bj[1])
                ix2, iy2 = min(bi[2], bj[2]), min(bi[3], bj[3])
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                if inter / ai >= contain_thresh:
                    suppressed = True
                    break
            if not suppressed:
                keep_all.append(i)
    return keep_all


def predict_tiled(
    model: YOLO,
    img: np.ndarray,
    conf: float,
    tile_size: int = 1024,
    overlap: int = 200,
    iou_thresh: float = 0.45,
) -> Tuple[List[List[float]], List[float], List[int]]:
    """Runs sliding window patch inference over a high-resolution image,
    preserving full optical clarity for microscopic defects."""
    h, w = img.shape[:2]

    # If the image is already small, run standard inference directly
    if w <= tile_size and h <= tile_size:
        results = model.predict(img, conf=conf, verbose=False)[0]
        boxes = [b.xyxy[0].tolist() for b in results.boxes]
        scores = [float(b.conf[0]) for b in results.boxes]
        clss = [int(b.cls[0]) for b in results.boxes]
        return boxes, scores, clss

    step = max(100, tile_size - overlap)
    all_boxes, all_scores, all_clss = [], [], []

    y_points = list(range(0, h, step))
    x_points = list(range(0, w, step))

    for y in y_points:
        for x in x_points:
            x1 = min(x, max(0, w - tile_size))
            y1 = min(y, max(0, h - tile_size))
            x2 = min(x1 + tile_size, w)
            y2 = min(y1 + tile_size, h)

            tile = img[y1:y2, x1:x2]
            res = model.predict(tile, conf=conf, verbose=False)[0]
            for b in res.boxes:
                tb = b.xyxy[0].cpu().numpy()
                all_boxes.append([tb[0] + x1, tb[1] + y1, tb[2] + x1, tb[3] + y1])
                all_scores.append(float(b.conf[0]))
                all_clss.append(int(b.cls[0]))

    if not all_boxes:
        return [], [], []

    keep_indices = apply_nms(all_boxes, all_scores, all_clss, iou_thresh)
    kept_boxes = [all_boxes[i] for i in keep_indices]
    kept_scores = [all_scores[i] for i in keep_indices]
    kept_clss = [all_clss[i] for i in keep_indices]

    return kept_boxes, kept_scores, kept_clss


def filter_detections(
    boxes: List[List[float]],
    scores: List[float],
    clss: List[int],
    names: Dict[int, str],
    min_chip_size: int = 30,
    chip_conf_thresh: float = 0.45,
    default_conf_thresh: float = 0.25,
    crack_conf_thresh: float = None,
) -> Tuple[List[List[float]], List[float], List[int]]:
    """
    Filters raw detections to eliminate false positives:
      1. Chips: Must have confidence >= chip_conf_thresh (0.45) to eliminate table edges
         and ambient room shadows. Must have width and height >= min_chip_size (30px)
         to discard micro-pinholes, glaze flecks, and dust.
      2. Scratches & Cracks: Must have confidence >= default_conf_thresh (0.25) to catch
         fine hairline cracks without dropping genuine defects.
    """
    f_boxes, f_scores, f_clss = [], [], []
    for box, score, cls_id in zip(boxes, scores, clss):
        cls_name = names.get(cls_id, f"class_{cls_id}").lower()
        w = box[2] - box[0]
        h = box[3] - box[1]

        if cls_name == "chip":
            # Real chips are edge fractures: at least min_chip_size along edge, at least 8px depth
            if score < chip_conf_thresh:
                continue
            if max(w, h) < min_chip_size or min(w, h) < 8:
                continue
        elif cls_name == "crack" and crack_conf_thresh is not None:
            if score < crack_conf_thresh:
                continue
        else:
            if score < default_conf_thresh:
                continue

        f_boxes.append(box)
        f_scores.append(score)
        f_clss.append(cls_id)

    return f_boxes, f_scores, f_clss


def annotate_image(
    img: np.ndarray,
    boxes: List[List[float]],
    scores: List[float],
    clss: List[int],
    names: Dict[int, str],
) -> np.ndarray:
    """Draws clear, clean bounding boxes with badges and summary header."""
    out = img.copy()
    h, w = out.shape[:2]
    line_thickness = max(2, int(min(w, h) / 500))
    font_scale = max(0.5, min(w, h) / 1200)

    class_counts = {}

    for box, score, cls_id in zip(boxes, scores, clss):
        cls_name = names.get(cls_id, f"class_{cls_id}")
        class_counts[cls_name] = class_counts.get(cls_name, 0) + 1
        color = CLASS_COLORS.get(cls_name, DEFAULT_COLOR)

        x1, y1, x2, y2 = [int(v) for v in box]
        cv2.rectangle(out, (x1, y1), (x2, y2), color, line_thickness)

        label = f"{cls_name} {score:.0%}"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
        
        badge_y1 = max(0, y1 - th - baseline - 4)
        badge_y2 = y1
        badge_x2 = min(w, x1 + tw + 6)
        
        cv2.rectangle(out, (x1, badge_y1), (badge_x2, badge_y2), color, -1)
        cv2.putText(
            out,
            label,
            (x1 + 3, badge_y2 - baseline - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )

    # Top summary banner
    summary_text = (
        f"Defects Found ({len(boxes)}): " + ", ".join(f"{k}: {v}" for k, v in class_counts.items())
        if boxes
        else "No Defects Detected (Surface Clean)"
    )
    banner_color = (0, 0, 180) if boxes else (0, 150, 0)
    cv2.rectangle(out, (0, 0), (w, int(40 * font_scale * 1.5)), (20, 20, 20), -1)
    cv2.putText(
        out,
        summary_text,
        (15, int(26 * font_scale * 1.5)),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        banner_color if boxes else (0, 255, 100),
        2,
        cv2.LINE_AA,
    )

    return out


def live_frame(model, frame, args, names, conf, imgsz):
    """Fast single-pass detection on one camera frame (full-frame, resized)."""
    res = model.predict(frame, conf=0.15, imgsz=imgsz, verbose=False)[0]
    raw_boxes = [b.xyxy[0].tolist() for b in res.boxes]
    raw_scores = [float(b.conf[0]) for b in res.boxes]
    raw_clss = [int(b.cls[0]) for b in res.boxes]
    return filter_detections(
        raw_boxes, raw_scores, raw_clss, names,
        min_chip_size=args.min_chip_size, chip_conf_thresh=args.chip_conf,
        default_conf_thresh=conf, crack_conf_thresh=args.crack_conf,
    )


def accurate_pass(model, frame, args, names, conf):
    """High-accuracy tiled pass (same pipeline as the benchmark) on one captured frame."""
    raw_boxes, raw_scores, raw_clss = predict_tiled(
        model, frame, conf=0.15, tile_size=args.tile_size, overlap=args.overlap
    )
    boxes, scores, clss = filter_detections(
        raw_boxes, raw_scores, raw_clss, names,
        min_chip_size=args.min_chip_size, chip_conf_thresh=args.chip_conf,
        default_conf_thresh=conf, crack_conf_thresh=args.crack_conf,
    )
    return annotate_image(frame, boxes, scores, clss, names), boxes, scores, clss


def main():
    parser = argparse.ArgumentParser(description="Surface Defect Detection Inference")
    parser.add_argument("--weights", type=str, required=True, help="Path to trained .pt file")
    parser.add_argument(
        "--source",
        type=str,
        required=True,
        help="Image path, directory of images, or camera index (e.g. 0)",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.35,
        help="Confidence threshold for scratches and cracks (default: 0.35)",
    )
    parser.add_argument(
        "--chip-conf",
        type=float,
        default=0.55,
        help="Confidence threshold for chips to eliminate false glaze spots (default: 0.55)",
    )
    parser.add_argument(
        "--min-chip-size",
        type=int,
        default=20,
        help="Minimum length in px for chips along fracture (default: 20)",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=1024,
        help="Inference resolution: 1024 (recommended for high-res) or 640/800 for laptop CPU (default: 1024)",
    )
    parser.add_argument(
        "--tiled",
        action="store_true",
        default=False,
        help="Use sliding-window tiled inference (default: False, full-frame is recommended)",
    )
    parser.add_argument(
        "--no-tiled",
        dest="tiled",
        action="store_false",
        help="Disable tiled inference and use standard resized YOLO inference",
    )
    parser.add_argument("--tile-size", type=int, default=1024, help="Tile size in pixels (default: 1024)")
    parser.add_argument("--overlap", type=int, default=200, help="Tile overlap in pixels (default: 200)")
    parser.add_argument("--crack-conf", type=float, default=0.50,
                        help="Confidence threshold for cracks (default: 0.50, as in the calibrated benchmark)")
    parser.add_argument("--live-imgsz", type=int, default=640,
                        help="Resolution for the live preview pass (default 640; lower = faster on CPU)")
    parser.add_argument("--skip", type=int, default=2,
                        help="Live mode: run detection on every Nth frame and reuse the boxes in between (default 2)")
    parser.add_argument("--cam-width", type=int, default=1280, help="Requested camera width (default 1280)")
    parser.add_argument("--cam-height", type=int, default=720, help="Requested camera height (default 720)")
    parser.add_argument("--device", type=str, default=None, help="Force device, e.g. 'cpu' or '0' (default: auto)")
    parser.add_argument("--save", action="store_true", help="Save annotated output images to runs/detect/predict")
    args = parser.parse_args()

    model = YOLO(args.weights)
    names = model.names
    if args.device:
        model.to(args.device)
    try:
        print(f"[INFO] Running on: {next(model.model.parameters()).device}")
    except Exception:
        pass

    out_dir = ROOT / "runs" / "detect" / "predict"
    if args.save:
        out_dir.mkdir(parents=True, exist_ok=True)

    is_camera_index = args.source.isdigit()
    is_stream_url = args.source.startswith(("rtsp://", "http://", "https://"))

    # Live camera or video stream
    if is_camera_index or is_stream_url:
        source = int(args.source) if is_camera_index else args.source

        # Fast directshow open on Windows
        cap = None
        if is_camera_index and hasattr(cv2, "CAP_DSHOW"):
            cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap = None
        if cap is None or not cap.isOpened():
            cap = cv2.VideoCapture(source)

        if not cap.isOpened():
            print(f"\n[ERROR] Could not open camera or video source: {args.source}")
            print("Tip: If using a webcam or phone, verify that no other app (like Windows Camera or Zoom) is using it.")
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.cam_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.cam_height)
        window_name = "Surface Defect Detection (Live Inspection)"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 1280, 720)

        current_conf = args.conf
        prev_time = time.time()
        fps = 0.0
        frame_no = 0
        boxes, scores, clss = [], [], []

        print("\n" + "=" * 75)
        print(f" [LIVE CAMERA ACTIVE] Connected to source: {args.source}")
        print(" The live view is a FAST PREVIEW (single resized pass).")
        print(" For the accurate result, hold the tile steady and press SPACE:")
        print(" it runs the high-accuracy tiled pipeline on that frame.")
        print(" Interactive Controls:")
        print("   [SPACE]      : Capture frame + high-accuracy tiled analysis")
        print("   [q] or [ESC] : Exit live inspection window")
        print("   [s]          : Save current live frame with bounding boxes to disk")
        print("   [+] or []]   : Increase sensitivity (lower threshold)")
        print("   [-] or [[]   : Decrease sensitivity (raise threshold)")
        print("=" * 75 + "\n")

        snapshots_dir = ROOT / "runs" / "detect" / "predict"
        snapshots_dir.mkdir(parents=True, exist_ok=True)

        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                print("[WARNING] Frame dropped or camera disconnected.")
                break

            frame_no += 1
            if frame_no % max(1, args.skip) == 0:
                boxes, scores, clss = live_frame(model, frame, args, names, current_conf, args.live_imgsz)

            annotated = annotate_image(frame, boxes, scores, clss, names)

            # Calculate FPS
            curr_time = time.time()
            fps = 0.9 * fps + 0.1 * (1.0 / max(1e-4, curr_time - prev_time))
            prev_time = curr_time

            # Bottom status HUD
            hud_text = f"FAST PREVIEW | FPS: {fps:.1f} | Conf: {current_conf:.2f} | [SPACE] Accurate scan  [s] Save  [+/-] Conf  [q] Quit"
            fh, fw = annotated.shape[:2]
            cv2.rectangle(annotated, (0, fh - 35), (fw, fh), (20, 20, 20), -1)
            cv2.putText(
                annotated,
                hud_text,
                (15, fh - 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (220, 220, 220),
                1,
                cv2.LINE_AA,
            )

            cv2.imshow(window_name, annotated)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q"), 27):  # 27 is ESC
                break
            elif key == 32:  # SPACE: accurate tiled pass on the captured frame
                print("[SCAN] Running high-accuracy tiled analysis on captured frame...")
                t0 = time.time()
                result_img, rb, rs, rc = accurate_pass(model, frame.copy(), args, names, current_conf)
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                out_path = snapshots_dir / f"accurate_scan_{timestamp}.jpg"
                cv2.imwrite(str(out_path), result_img)
                print(f"[SCAN DONE] {len(rb)} defect(s) in {time.time() - t0:.1f}s -> {out_path}")
                cv2.namedWindow("Accurate Scan Result", cv2.WINDOW_NORMAL)
                cv2.resizeWindow("Accurate Scan Result", 1280, 720)
                cv2.imshow("Accurate Scan Result", result_img)
            elif key in (ord("s"), ord("S")):
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                snap_path = snapshots_dir / f"live_snapshot_{timestamp}.jpg"
                cv2.imwrite(str(snap_path), annotated)
                print(f"[SNAPSHOT SAVED] {snap_path}")
            elif key in (ord("+"), ord("="), ord("]")):
                current_conf = max(0.05, round(current_conf - 0.05, 2))
                print(f"[SENSITIVITY] Increased sensitivity (lower threshold): conf = {current_conf:.2f}")
            elif key in (ord("-"), ord("_"), ord("[")):
                current_conf = min(0.95, round(current_conf + 0.05, 2))
                print(f"[SENSITIVITY] Stricter filtering (higher threshold): conf = {current_conf:.2f}")

        cap.release()
        cv2.destroyAllWindows()
        return

    # Image or directory of images
    src_path = Path(args.source)
    if src_path.is_file():
        image_files = [src_path]
    elif src_path.is_dir():
        image_files = sorted(
            [p for p in src_path.iterdir() if p.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp", ".webp"]]
        )
    else:
        print(f"Error: Source '{args.source}' does not exist.")
        return

    print(f"\nProcessing {len(image_files)} image(s) using {'Tiled (Patch-Based)' if args.tiled else 'Standard'} Inference (Conf: {args.conf:.2f})...")
    print("=" * 80)

    for img_path in image_files:
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"Warning: Failed to load {img_path.name}")
            continue

        h, w = img.shape[:2]
        if args.tiled:
            raw_boxes, raw_scores, raw_clss = predict_tiled(
                model, img, conf=0.15, tile_size=args.tile_size, overlap=args.overlap
            )
        else:
            res = model.predict(img, conf=0.15, imgsz=args.imgsz, verbose=False)[0]
            raw_boxes = [b.xyxy[0].tolist() for b in res.boxes]
            raw_scores = [float(b.conf[0]) for b in res.boxes]
            raw_clss = [int(b.cls[0]) for b in res.boxes]

        boxes, scores, clss = filter_detections(
            raw_boxes,
            raw_scores,
            raw_clss,
            names,
            min_chip_size=args.min_chip_size,
            chip_conf_thresh=args.chip_conf,
            default_conf_thresh=args.conf,
            crack_conf_thresh=args.crack_conf,
        )

        print(f"\nFile: {img_path.name} ({w}x{h} px)")
        if not boxes:
            print("  -> Clean: No defects detected.")
        else:
            class_counts = {}
            for box, score, cls_id in zip(boxes, scores, clss):
                c_name = names.get(cls_id, f"class_{cls_id}")
                class_counts[c_name] = class_counts.get(c_name, 0) + 1
                b_int = [round(v) for v in box]
                print(f"  [{c_name.upper():<7}] Conf: {score:.1%} at {b_int}")

            summary = ", ".join(f"{k}: {v}" for k, v in class_counts.items())
            print(f"  Summary: {len(boxes)} total defects ({summary})")

        if args.save:
            annotated = annotate_image(img, boxes, scores, clss, names)
            out_file = out_dir / f"pred_{img_path.name}"
            cv2.imwrite(str(out_file), annotated)
            print(f"  Saved -> {out_file}")

    print("\n" + "=" * 80)
    if args.save:
        print(f"All annotated images saved to: {out_dir}\n")


if __name__ == "__main__":
    main()
