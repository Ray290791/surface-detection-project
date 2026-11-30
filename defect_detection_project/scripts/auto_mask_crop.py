"""
auto_mask_crop.py

Detects and removes the background (wall/table) from corner and edge defect crops 
(e.g., chipped tile edges), saving them as transparent RGBA PNGs.

When these transparent crops are processed by synthetic_augment.py, only the 
actual chipped/defective material is pasted onto clean tile backgrounds, completely 
eliminating rectangular wall patches and halos.

Usage:
    # Process a single crop:
    python auto_mask_crop.py --input ../real_defects/crops/chip_01.png

    # Process all chip crops automatically:
    python auto_mask_crop.py --all-chips

    # Adjust tolerance if too much or too little is removed (default is 25):
    python auto_mask_crop.py --input ../real_defects/crops/chip_06.png --tolerance 30
"""

import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CROPS_DIR = ROOT / "real_defects" / "crops"


def mask_background(img_bgr: np.ndarray, tolerance: float = 25.0) -> np.ndarray:
    """
    Identifies background pixels connected to the borders and returns a 4-channel BGRA image.
    Alpha = 0 for background, Alpha = 255 for defect / tile surface.
    """
    h, w = img_bgr.shape[:2]

    # Sample candidate background colors from all 4 borders
    border_pixels = np.vstack([
        img_bgr[0, :],         # top border
        img_bgr[h - 1, :],     # bottom border
        img_bgr[:, 0],         # left border
        img_bgr[:, w - 1],     # right border
    ])

    # The background wall in tile photos is typically the brightest/most neutral border region
    # We find the dominant light cluster among border pixels
    brightness = np.mean(border_pixels, axis=1)
    bright_border_samples = border_pixels[brightness >= np.percentile(brightness, 60)]
    if len(bright_border_samples) == 0:
        bright_border_samples = border_pixels

    bg_color = np.median(bright_border_samples, axis=0).astype(np.float32)

    # Compute color distance from background color
    color_dist = np.linalg.norm(img_bgr.astype(np.float32) - bg_color, axis=2)

    # Initial candidate background mask: pixels close to the background color
    candidate_bg = (color_dist <= tolerance).astype(np.uint8)

    # Only remove candidate background that is CONNECTED to the image borders
    # (prevents accidentally removing bright specular highlights inside the defect)
    connected_bg = np.zeros_like(candidate_bg)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(candidate_bg, connectivity=8)

    border_labels = set()
    border_labels.update(labels[0, :])
    border_labels.update(labels[h - 1, :])
    border_labels.update(labels[:, 0])
    border_labels.update(labels[:, w - 1])

    for lbl in border_labels:
        if lbl != 0:
            connected_bg[labels == lbl] = 255

    # Slight morphological clean up: close small holes in foreground, smooth edges
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    connected_bg = cv2.morphologyEx(connected_bg, cv2.MORPH_CLOSE, kernel)

    # Foreground alpha: 255 where NOT background, 0 where background
    alpha = np.where(connected_bg == 255, 0, 255).astype(np.uint8)

    # Remove small isolated speckles from foreground
    fg_num, fg_labels, fg_stats, _ = cv2.connectedComponentsWithStats((alpha > 0).astype(np.uint8), connectivity=8)
    clean_alpha = np.zeros_like(alpha)
    for i in range(1, fg_num):
        if fg_stats[i, cv2.CC_STAT_AREA] >= 80:
            clean_alpha[fg_labels == i] = 255
    alpha = clean_alpha

    # Build BGRA output
    bgra = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2BGRA)
    bgra[:, :, 3] = alpha
    return bgra


def process_file(file_path: Path, tolerance: float = 25.0, in_place: bool = True):
    print(f"Processing: {file_path.name}")
    img = cv2.imread(str(file_path), cv2.IMREAD_COLOR)
    if img is None:
        print(f"  [ERROR] Could not read {file_path}")
        return False

    bgra = mask_background(img, tolerance=tolerance)
    alpha = bgra[:, :, 3]
    h, w = alpha.shape
    kept_pct = (np.sum(alpha > 0) / (h * w)) * 100.0

    print(f"  Kept {kept_pct:.1f}% as defect/tile (removed {100.0 - kept_pct:.1f}% background)")

    if kept_pct < 10.0 or kept_pct > 99.0:
        print("  [WARN] Mask kept almost nothing or everything. Try adjusting --tolerance.")

    if in_place:
        backup_path = file_path.with_suffix(".png.bak")
        if not backup_path.exists():
            shutil.copy2(file_path, backup_path)
            print(f"  Backup saved to: {backup_path.name}")
        cv2.imwrite(str(file_path), bgra)
        print(f"  Updated in-place: {file_path.name} (now 4-channel transparent PNG)")
    else:
        out_path = file_path.with_name(f"{file_path.stem}_masked.png")
        cv2.imwrite(str(out_path), bgra)
        print(f"  Saved masked copy to: {out_path.name}")
    return True


def main():
    parser = argparse.ArgumentParser(description="Auto-mask background out of defect crops.")
    parser.add_argument("--input", type=str, default=None, help="Path to a single crop image file")
    parser.add_argument("--all-chips", action="store_true", help="Process all chip_*.png crops in real_defects/crops")
    parser.add_argument("--tolerance", type=float, default=25.0, help="Color distance threshold (default: 25)")
    parser.add_argument("--no-replace", action="store_true", help="Save as new file instead of overwriting")
    args = parser.parse_args()

    in_place = not args.no_replace

    if args.input:
        target = Path(args.input)
        if not target.exists():
            print(f"File not found: {target}")
            return
        process_file(target, tolerance=args.tolerance, in_place=in_place)
    elif args.all_chips:
        chip_files = sorted(CROPS_DIR.glob("chip_*.png"))
        if not chip_files:
            print(f"No chip_*.png files found in {CROPS_DIR}")
            return
        print(f"Found {len(chip_files)} chip crops. Processing with tolerance={args.tolerance}...\n")
        for f in chip_files:
            process_file(f, tolerance=args.tolerance, in_place=in_place)
            print()
    else:
        print("Please provide --input <file> or --all-chips.")
        print("Example: python auto_mask_crop.py --all-chips")


if __name__ == "__main__":
    main()
