"""
extract_all_real_crops.py — Extract High-Resolution Defect Crops from Original 4K Captures

Slices every labeled defect (scratch, chip, crack) directly from the 4K uncompressed
camera originals with adaptive padding, alpha feathering, and edge masking.
"""

from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BACKUP_DIR = ROOT.parent / "raw_photos" / "original_uncropped_backup"
OUT_CROPS_DIR = ROOT / "real_defects" / "crops"

CLASS_NAMES = {
    0: "scratch",
    1: "chip",
    2: "crack",
}


def mask_chip_background(crop_bgr: np.ndarray, tolerance: float = 28.0) -> np.ndarray:
    """Creates a 4-channel BGRA image with transparent background for edge chips."""
    h, w = crop_bgr.shape[:2]
    if h < 5 or w < 5:
        return cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2BGRA)

    border_pixels = np.vstack([
        crop_bgr[0, :],
        crop_bgr[h - 1, :],
        crop_bgr[:, 0],
        crop_bgr[:, w - 1],
    ])
    brightness = np.mean(border_pixels, axis=1)
    bright_samples = border_pixels[brightness >= np.percentile(brightness, 60)]
    if len(bright_samples) == 0:
        bright_samples = border_pixels
    bg_color = np.median(bright_samples, axis=0).astype(np.float32)

    dist = np.linalg.norm(crop_bgr.astype(np.float32) - bg_color, axis=2)
    candidate_bg = (dist <= tolerance).astype(np.uint8)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(candidate_bg, connectivity=8)
    border_labels = set(labels[0, :]) | set(labels[h - 1, :]) | set(labels[:, 0]) | set(labels[:, w - 1])
    border_labels.discard(0)

    bg_mask = np.isin(labels, list(border_labels)).astype(np.uint8) * 255
    defect_alpha = 255 - bg_mask

    # Subtle gaussian blur on alpha for seamless blend
    defect_alpha = cv2.GaussianBlur(defect_alpha, (5, 5), 0)
    bgra = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2BGRA)
    bgra[:, :, 3] = defect_alpha
    return bgra


def main():
    OUT_CROPS_DIR.mkdir(parents=True, exist_ok=True)
    txt_files = sorted(BACKUP_DIR.glob("*.txt"))

    print(f"Extracting high-resolution crops from {len(txt_files)} 4K source images...")
    extracted_counts = {0: 0, 1: 0, 2: 0}

    for txt_path in txt_files:
        img_path = txt_path.with_suffix(".jpg")
        if not img_path.exists():
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]

        with open(txt_path, "r") as f:
            lines = [l.strip().split() for l in f if l.strip()]

        stem = txt_path.stem[-6:]  # last 6 chars of timestamp
        for idx, parts in enumerate(lines):
            cls_id = int(parts[0])
            if cls_id not in CLASS_NAMES:
                continue

            xc, yc, bw, bh = map(float, parts[1:5])
            x1 = int((xc - bw / 2) * w)
            y1 = int((yc - bh / 2) * h)
            x2 = int((xc + bw / 2) * w)
            y2 = int((yc + bh / 2) * h)

            # Add 12% context padding
            pad_x = max(4, int((x2 - x1) * 0.12))
            pad_y = max(4, int((y2 - y1) * 0.12))
            cx1 = max(0, x1 - pad_x)
            cy1 = max(0, y1 - pad_y)
            cx2 = min(w, x2 + pad_x)
            cy2 = min(h, y2 + pad_y)

            crop = img[cy1:cy2, cx1:cx2]
            if crop.size == 0 or crop.shape[0] < 8 or crop.shape[1] < 8:
                continue

            cls_name = CLASS_NAMES[cls_id]
            out_name = f"{cls_name}_src{stem}_{idx:02d}.png"
            out_file = OUT_CROPS_DIR / out_name

            if cls_name == "chip":
                bgra = mask_chip_background(crop)
                cv2.imwrite(str(out_file), bgra)
            else:
                # Save RGBA with feathered alpha border
                bgra = cv2.cvtColor(crop, cv2.COLOR_BGR2BGRA)
                ch, cw = crop.shape[:2]
                alpha = np.full((ch, cw), 255, dtype=np.uint8)
                # Soft vignette at crop edges
                cv2.rectangle(alpha, (0, 0), (cw - 1, ch - 1), 0, 2)
                alpha = cv2.GaussianBlur(alpha, (5, 5), 0)
                bgra[:, :, 3] = alpha
                cv2.imwrite(str(out_file), bgra)

            extracted_counts[cls_id] += 1

    print("\nExtraction Complete! Summary of extracted defect crops in real_defects/crops/:")
    for c, name in CLASS_NAMES.items():
        print(f"  {name.capitalize():<10}: {extracted_counts[c]} high-res crops")
    print(f"Total new crops available: {sum(extracted_counts.values())}\n")


if __name__ == "__main__":
    main()

