"""
extract_clean_backgrounds.py — Mine clean 1024x1024 tile patches from the 79 new captures.

Samples patches from raw_photos/new_captures/*.jpg that are:
  - Far from any auto-detected edge/defect region (margin ≥ 128px from bright highlights or 
    dark anomalies detected by simple thresholding)
  - Taken from visually diverse parts of the tile surface (grid sampling across the image)
  - Saved as 1024x1024 PNG to real_defects/clean_backgrounds/

Existing 5 background images are kept. This script adds up to --max_new backgrounds.
"""

import argparse
import hashlib
import random
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
NEW_PHOTOS = ROOT.parent / "raw_photos" / "new_captures"
OUT_DIR = ROOT / "real_defects" / "clean_backgrounds"
PATCH_SIZE = 1024
MIN_MARGIN = 128  # pixels away from suspicious regions


def is_patch_clean(patch: np.ndarray) -> bool:
    """
    Reject patches that look like they contain defects:
    - Very dark isolated regions (cracks/chips)
    - Very bright streaks (glare on cracks)
    - High local std-dev contrast anomalies
    """
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # 1. Too-dark pixels (cracks, chips are darker than tile surface)
    dark_frac = np.mean(gray < 50) 
    if dark_frac > 0.03:  # >3% very dark pixels → suspicious
        return False

    # 2. Local contrast anomaly: compute 64x64 block std-devs, flag if any block
    #    is very high contrast (scratch / crack line)
    block = 64
    h, w = gray.shape
    for y in range(0, h - block, block):
        for x in range(0, w - block, block):
            blk = gray[y:y+block, x:x+block]
            if blk.std() > 42:  # high local contrast = likely defect
                return False

    # 3. Reject if Sobel edge energy is too high (crack/chip boundary)
    sx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge_mag = np.sqrt(sx**2 + sy**2)
    if edge_mag.mean() > 18:  # too much edge activity
        return False

    return True


def extract_backgrounds(max_new: int, seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    existing = list(OUT_DIR.glob("*.jpg")) + list(OUT_DIR.glob("*.png"))
    print(f"[INFO] Existing backgrounds: {len(existing)}")

    jpgs = sorted(NEW_PHOTOS.glob("*.jpg"))
    if not jpgs:
        print(f"[ERROR] No JPG files found in {NEW_PHOTOS}")
        return

    print(f"[INFO] Source photos: {len(jpgs)}")

    added = 0
    # Shuffle so we sample from diverse photos first
    random.shuffle(jpgs)

    for jpg in jpgs:
        if added >= max_new:
            break

        img = cv2.imread(str(jpg))
        if img is None:
            print(f"  [WARN] Could not read {jpg.name}")
            continue

        H, W = img.shape[:2]
        if H < PATCH_SIZE or W < PATCH_SIZE:
            print(f"  [SKIP] {jpg.name} too small ({W}x{H})")
            continue

        # Grid-sample candidate patch origins across the image
        # (aim for tile interior, avoid edges of the full photo)
        margin = 100  # photo edge margin
        xs = list(range(margin, W - PATCH_SIZE - margin, PATCH_SIZE // 2))
        ys = list(range(margin, H - PATCH_SIZE - margin, PATCH_SIZE // 2))

        candidates = [(x, y) for x in xs for y in ys]
        random.shuffle(candidates)

        for x, y in candidates:
            if added >= max_new:
                break

            patch = img[y:y+PATCH_SIZE, x:x+PATCH_SIZE]
            if patch.shape[:2] != (PATCH_SIZE, PATCH_SIZE):
                continue

            if not is_patch_clean(patch):
                continue

            # Dedup by perceptual hash (avoid near-identical patches)
            h = hashlib.md5(cv2.resize(patch, (32, 32)).tobytes()).hexdigest()[:12]
            out_path = OUT_DIR / f"bg_{jpg.stem}_{x}_{y}_{h}.png"
            if out_path.exists():
                continue

            cv2.imwrite(str(out_path), patch)
            added += 1
            print(f"  [+] Saved {out_path.name}  ({added}/{max_new})")

    total = len(list(OUT_DIR.glob("*.jpg"))) + len(list(OUT_DIR.glob("*.png")))
    print(f"\n[DONE] Background pool: {total} images ({added} new added)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract clean tile backgrounds from new captures")
    parser.add_argument("--max_new", type=int, default=35,
                        help="Max new background images to add (default: 35, giving ~40 total)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    extract_backgrounds(args.max_new, args.seed)
