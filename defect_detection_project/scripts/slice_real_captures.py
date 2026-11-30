"""
slice_real_captures.py — Slices labeled 4K photos from raw_photos/new_captures into 1024x1024
real training tiles in dataset/images/train and dataset/labels/train.
"""

import random
from pathlib import Path
import cv2

ROOT = Path(__file__).resolve().parent.parent
NEW_CAPTURES = ROOT.parent / "raw_photos" / "new_captures"
TRAIN_IMG = ROOT / "dataset" / "images" / "train"
TRAIN_LBL = ROOT / "dataset" / "labels" / "train"


def main():
    TRAIN_IMG.mkdir(parents=True, exist_ok=True)
    TRAIN_LBL.mkdir(parents=True, exist_ok=True)

    # Clean any previous real_tile_ files
    for d in (TRAIN_IMG, TRAIN_LBL):
        for f in d.glob("real_tile_*"):
            f.unlink()

    img_files = sorted(NEW_CAPTURES.glob("*.jpg"))
    tile_size = 1024
    overlap = 250
    step = tile_size - overlap

    pos_count = 0
    neg_candidates = []

    for img_path in img_files:
        txt_path = img_path.with_suffix(".txt")
        if not txt_path.exists():
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]

        gt_boxes = []
        with open(txt_path, "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                cls_id = int(parts[0])
                xc, yc, bw, bh = map(float, parts[1:5])
                x1 = (xc - bw / 2) * w
                y1 = (yc - bh / 2) * h
                x2 = (xc + bw / 2) * w
                y2 = (yc + bh / 2) * h
                gt_boxes.append((cls_id, x1, y1, x2, y2))

        y_starts = list(range(0, max(1, h - tile_size + 1), step))
        if y_starts[-1] + tile_size < h:
            y_starts.append(h - tile_size)
        x_starts = list(range(0, max(1, w - tile_size + 1), step))
        if x_starts[-1] + tile_size < w:
            x_starts.append(w - tile_size)

        for y0 in y_starts:
            for x0 in x_starts:
                x1_t, y1_t = x0, y0
                x2_t, y2_t = x0 + tile_size, y0 + tile_size

                tile_labels = []
                for cls_id, bx1, by1, bx2, by2 in gt_boxes:
                    ix1 = max(bx1, x1_t)
                    iy1 = max(by1, y1_t)
                    ix2 = min(bx2, x2_t)
                    iy2 = min(by2, y2_t)
                    if ix2 <= ix1 or iy2 <= iy1:
                        continue
                    inter_area = (ix2 - ix1) * (iy2 - iy1)
                    box_area = max(1.0, (bx2 - bx1) * (by2 - by1))
                    if inter_area / box_area < 0.5:
                        continue

                    lx1 = ix1 - x1_t
                    ly1 = iy1 - y1_t
                    lx2 = ix2 - x1_t
                    ly2 = iy2 - y1_t
                    if (lx2 - lx1) < 6 or (ly2 - ly1) < 6:
                        continue

                    lxc = (lx1 + lx2) / 2.0 / tile_size
                    lyc = (ly1 + ly2) / 2.0 / tile_size
                    lw = (lx2 - lx1) / tile_size
                    lh = (ly2 - ly1) / tile_size
                    tile_labels.append(f"{cls_id} {lxc:.6f} {lyc:.6f} {lw:.6f} {lh:.6f}")

                if tile_labels:
                    tile = img[y1_t:y2_t, x1_t:x2_t]
                    fname = f"real_tile_{img_path.stem}_{x0}_{y0}"
                    cv2.imwrite(str(TRAIN_IMG / f"{fname}.jpg"), tile, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                    with open(TRAIN_LBL / f"{fname}.txt", "w") as lf:
                        lf.write("\n".join(tile_labels) + "\n")
                    pos_count += 1
                else:
                    neg_candidates.append((img_path, x0, y0))

    # Sample up to 150 clean background tiles from the real 4K photos
    random.seed(42)
    sampled_neg = random.sample(neg_candidates, min(150, len(neg_candidates)))
    neg_count = 0
    for img_path, x0, y0 in sampled_neg:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        tile = img[y0 : y0 + tile_size, x0 : x0 + tile_size]
        fname = f"real_tile_neg_{img_path.stem}_{x0}_{y0}"
        cv2.imwrite(str(TRAIN_IMG / f"{fname}.jpg"), tile, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        with open(TRAIN_LBL / f"{fname}.txt", "w") as lf:
            lf.write("")
        neg_count += 1

    print(f"Real 4K Tile Slicing Complete: {pos_count} positive tiles + {neg_count} negative tiles added to train.")


if __name__ == "__main__":
    main()
