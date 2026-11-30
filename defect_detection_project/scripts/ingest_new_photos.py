"""
ingest_new_photos.py — One-Click Ingestion of Verified Physical Photo Batches

Automates the complete pipeline when new photos arrive:
  1. Copies verified images and label (.txt) files into raw_photos/Group_A/.
  2. Extracts all newly labeled defect crops into real_defects/crops/ with alpha masking.
  3. Re-runs dataset synthesis (generate_dataset_v3.py) to incorporate new crops with balanced classes.
  4. Prepares the workspace for 1-click retraining.

Usage:
    python scripts/ingest_new_photos.py --source ../raw_photos/new_captures
"""

import argparse
from pathlib import Path
import shutil
import subprocess
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
GROUP_A = ROOT.parent / "raw_photos" / "Group_A"
CROPS_DIR = ROOT / "real_defects" / "crops"
CLASS_MAP = {0: "scratch", 1: "chip", 2: "crack"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=str, default=str(ROOT.parent / "raw_photos" / "new_captures"))
    args = parser.parse_args()

    src_dir = Path(args.source).resolve()
    if not src_dir.exists():
        print(f"[ERROR] Source folder does not exist: {src_dir}")
        return

    img_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    images = sorted([f for f in src_dir.iterdir() if f.suffix.lower() in img_extensions and not f.name.startswith("preview_")])

    if not images:
        print(f"[ERROR] No images found in {src_dir}")
        return

    print("=" * 80)
    print(" INGESTING NEW PHOTO BATCH INTO PROJECT PIPELINE")
    print(f" Source: {src_dir}")
    print(f" Target Group_A: {GROUP_A}")
    print("=" * 80 + "\n")

    GROUP_A.mkdir(parents=True, exist_ok=True)
    CROPS_DIR.mkdir(parents=True, exist_ok=True)

    ingested_count = 0
    extracted_crops = {0: 0, 1: 0, 2: 0}

    for img_path in images:
        txt_path = img_path.with_suffix(".txt")
        if not txt_path.exists():
            print(f"[WARNING] Skipping {img_path.name} (no matching .txt label file found)")
            continue

        # 1. Copy to Group_A
        dest_img = GROUP_A / img_path.name
        dest_txt = GROUP_A / txt_path.name
        shutil.copy2(img_path, dest_img)
        shutil.copy2(txt_path, dest_txt)
        ingested_count += 1

        # 2. Extract crops
        im = cv2.imread(str(img_path))
        if im is None:
            continue
        h, w = im.shape[:2]

        with open(txt_path) as f:
            for idx, line in enumerate(f):
                parts = line.strip().split()
                if not parts:
                    continue
                cls_id = int(parts[0])
                if cls_id not in CLASS_MAP:
                    continue
                xc, yc, bw, bh = map(float, parts[1:5])
                x1 = max(0, int((xc - bw / 2) * w))
                y1 = max(0, int((yc - bh / 2) * h))
                x2 = min(w, int((xc + bw / 2) * w))
                y2 = min(h, int((yc + bh / 2) * h))

                pad = max(4, int(min(x2 - x1, y2 - y1) * 0.15))
                crop = im[max(0, y1 - pad) : min(h, y2 + pad), max(0, x1 - pad) : min(w, x2 + pad)]
                if crop.size == 0 or crop.shape[0] < 8 or crop.shape[1] < 8:
                    continue

                c_name = CLASS_MAP[cls_id]
                out_name = f"{c_name}_new_{img_path.stem[-6:]}_{idx:02d}.png"
                out_crop_path = CROPS_DIR / out_name

                bgra_or_bgr = crop  # Save 3-channel BGR so generate_dataset_v2 extracts smooth defect mask
                cv2.imwrite(str(out_crop_path), bgra_or_bgr)
                extracted_crops[cls_id] = extracted_crops.get(cls_id, 0) + 1

        print(f"Ingested: {img_path.name} -> Copied and extracted crops")

    print("\n" + "=" * 80)
    print(f" Ingestion Summary:")
    print(f"   Images moved to Group_A : {ingested_count}")
    print(f"   New Scratches extracted : {extracted_crops.get(0, 0)}")
    print(f"   New Chips extracted     : {extracted_crops.get(1, 0)}")
    print(f"   New Cracks extracted    : {extracted_crops.get(2, 0)}")
    print("=" * 80 + "\n")

    # 3. Regenerate dataset with the new crops
    print("Re-running dataset generation (generate_dataset_v2.py)...")
    py_exe = sys.executable
    gen_script = ROOT / "scripts" / "generate_dataset_v2.py"
    subprocess.run([py_exe, str(gen_script)], check=True)

    print("\n" + "=" * 80)
    print(" PIPELINE REFRESH COMPLETE!")
    print(" Your new photos are integrated, crops extracted, and training dataset regenerated.")
    print(" You can now run 'train_on_rtx_gpu.bat' to train the updated model!")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()

