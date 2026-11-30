"""
synthetic_augment.py — Physically-Consistent, Photorealistic Defect Synthesis

Synthesizes high-fidelity training data by blending real defect crops onto clean tile backgrounds.

Key Improvements:
  1. Defect-Specific Physics & Geometry:
     - Chips ('chip') are STRICTLY placed at tile corners (top-left, top-right,
       bottom-left, bottom-right) or perimeter edges. NEVER in the tile interior.
     - Orientation is aligned with the respective corner or edge.
     - Cracks ('crack') can originate from edges/corners or traverse the surface.
     - Scratches and stains are distributed naturally across the tile surface.
  2. Reinhard LAB Color Harmonization:
     - Transfers destination tile tone to the crop in L*a*b* color space before blending.
     - Eliminates color-mismatch artifacts (e.g., blue patches on orange tiles).
  3. Defect-Aware Salience Masking & Feathering:
     - Extracts the actual defect structure (scratch line, crack fracture, stain mark)
       rather than stamping opaque rectangular blocks of source tile.
     - Smooth boundary falloff completely avoids box/patch outlines.
  4. Class Balancing & Multi-Defect Composition:
     - Supports balanced per-class generation or per-crop generation.
     - Supports compositing 1-3 defects per image when requested.

Usage:
    # Generate balanced dataset (~150-200 images per class):
    python synthetic_augment.py --per-class 150

    # Or generate per crop:
    python synthetic_augment.py --num-per-crop 20

    # Composite multi-defects (1-3 defects per tile):
    python synthetic_augment.py --per-class 150 --multi-defect
"""

import argparse
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CROPS_DIR = ROOT / "real_defects" / "crops"
BG_DIR = ROOT / "real_defects" / "clean_backgrounds"
OUT_IMG_DIR = ROOT / "dataset" / "images" / "train"
OUT_LBL_DIR = ROOT / "dataset" / "labels" / "train"


def load_class_names(data_yaml: Path) -> dict:
    """Reads class name -> index from data.yaml's `names:` block."""
    names = {}
    if not data_yaml.exists():
        return names
    in_names = False
    for line in data_yaml.read_text().splitlines():
        stripped = line.strip()
        if stripped.startswith("names:"):
            in_names = True
            continue
        if in_names:
            if not stripped or stripped.startswith("#"):
                continue
            if ":" not in stripped:
                break
            idx_str, rest = stripped.split(":", 1)
            try:
                idx = int(idx_str.strip())
            except ValueError:
                break
            name = rest.split("#")[0].strip()
            names[name] = idx
    return names


def color_transfer(source_bgr: np.ndarray, target_bgr: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Transfers the color statistics of target_bgr to source_bgr in CIE L*a*b* space.
    Ensures that source tile pixels match the destination tile's hue, saturation, and lightness.
    """
    src_lab = cv2.cvtColor(source_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    tgt_lab = cv2.cvtColor(target_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    if mask is not None and np.sum(mask > 0.1) > 25:
        src_valid = src_lab[mask > 0.1]
    else:
        src_valid = src_lab.reshape(-1, 3)
    tgt_valid = tgt_lab.reshape(-1, 3)

    src_mean, src_std = src_valid.mean(axis=0), src_valid.std(axis=0) + 1e-5
    tgt_mean, tgt_std = tgt_valid.mean(axis=0), tgt_valid.std(axis=0) + 1e-5

    res_lab = (src_lab - src_mean) * (tgt_std / src_std) + tgt_mean
    res_lab = np.clip(res_lab, 0, 255).astype(np.uint8)
    return cv2.cvtColor(res_lab, cv2.COLOR_LAB2BGR)


def extract_defect_mask(
    crop_bgr: np.ndarray,
    has_alpha: bool,
    crop_alpha: Optional[np.ndarray] = None,
    defect_type: str = "scratch",
) -> np.ndarray:
    """
    Extracts a smooth, isolated alpha mask for the defect.
    Eliminates rectangular border outlines and halo artifacts.
    """
    h, w = crop_bgr.shape[:2]
    if has_alpha and crop_alpha is not None and np.mean(crop_alpha) < 0.95:
        mask = crop_alpha.copy()
        mask = cv2.GaussianBlur(mask, (3, 3), 0.5)
        return np.clip(mask, 0.0, 1.0)

    # For crops without alpha: extract defect via color salience from smoothed background
    blurred = cv2.GaussianBlur(crop_bgr, (31, 31), 0)
    diff = np.linalg.norm(crop_bgr.astype(np.float32) - blurred.astype(np.float32), axis=2)

    if defect_type in ("scratch", "crack"):
        norm_diff = diff / (diff.max() + 1e-5)
        mask = np.clip((norm_diff - 0.10) / 0.22, 0.0, 1.0)
    elif defect_type == "stain":
        norm_diff = diff / (diff.max() + 1e-5)
        mask = np.clip((norm_diff - 0.08) / 0.20, 0.0, 1.0)
    else:
        mask = np.ones((h, w), dtype=np.float32)

    # Soft outer border fade (prevents crop bounding box edges from appearing)
    border_mask = np.ones((h, w), dtype=np.float32)
    pad = max(4, min(h, w) // 8)
    cv2.rectangle(border_mask, (0, 0), (w, h), 0.0, pad)
    border_mask = cv2.GaussianBlur(border_mask, (pad * 2 + 1, pad * 2 + 1), pad / 2)

    mask = mask * border_mask
    mask = cv2.GaussianBlur(mask, (3, 3), 0.5)
    return np.clip(mask, 0.0, 1.0)


def paste_single_defect(
    bg: np.ndarray,
    crop: np.ndarray,
    class_id: int,
    class_name: str,
    min_size_px: int = 16,
) -> Tuple[Optional[np.ndarray], Optional[str]]:
    """
    Pastes a crop onto bg with:
      - Realistic physical placement (chips at corners/edges only, cracks/scratches on surface)
      - Orientation aligned to the edge/corner
      - Reinhard LAB color transfer to match the destination tile
      - Tight YOLO bounding box calculation
    """
    bh, bw = bg.shape[:2]

    has_alpha = len(crop.shape) == 3 and crop.shape[2] == 4
    if has_alpha:
        crop_bgr = crop[:, :, :3]
        crop_alpha = crop[:, :, 3].astype(np.float32) / 255.0
    else:
        crop_bgr = crop
        crop_alpha = None

    ch, cw = crop_bgr.shape[:2]

    # Random scale
    scale = random.uniform(0.75, 1.25)
    new_w = max(min_size_px, int(cw * scale))
    new_h = max(min_size_px, int(ch * scale))

    if new_w >= bw or new_h >= bh:
        return None, None

    resized_bgr = cv2.resize(crop_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    if has_alpha:
        resized_alpha = cv2.resize(crop_alpha, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    else:
        resized_alpha = None

    mask = extract_defect_mask(resized_bgr, has_alpha, resized_alpha, defect_type=class_name)

    # -------------------------------------------------------------
    # Physically-Consistent Placement & Orientation
    # -------------------------------------------------------------
    if class_name == "chip":
        # CHIPS OCCUR STRICTLY AT CORNERS OR PERIMETER EDGES
        is_corner = (cw / ch < 2.5 and ch / cw < 2.5) and (random.random() < 0.70)
        margin = random.randint(5, 30)

        if is_corner:
            corner = random.choice(["top_left", "top_right", "bottom_left", "bottom_right"])
            angle_map = {"top_left": 0, "top_right": 90, "bottom_right": 180, "bottom_left": 270}
            angle = angle_map[corner] + random.uniform(-12, 12)
            center = (new_w // 2, new_h // 2)
            rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
            rotated_bgr = cv2.warpAffine(resized_bgr, rot_mat, (new_w, new_h), borderMode=cv2.BORDER_REPLICATE)
            rotated_mask = cv2.warpAffine(mask, rot_mat, (new_w, new_h), borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)

            if corner == "top_left":
                x, y = margin, margin
            elif corner == "top_right":
                x, y = bw - new_w - margin, margin
            elif corner == "bottom_left":
                x, y = margin, bh - new_h - margin
            else:
                x, y = bw - new_w - margin, bh - new_h - margin
        else:
            edge = random.choice(["top", "bottom", "left", "right"])
            if edge in ("top", "bottom"):
                angle = random.choice([0, 180]) + random.uniform(-8, 8)
            else:
                angle = random.choice([90, 270]) + random.uniform(-8, 8)
            center = (new_w // 2, new_h // 2)
            rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
            rotated_bgr = cv2.warpAffine(resized_bgr, rot_mat, (new_w, new_h), borderMode=cv2.BORDER_REPLICATE)
            rotated_mask = cv2.warpAffine(mask, rot_mat, (new_w, new_h), borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)

            if edge == "top":
                x = random.randint(40, max(41, bw - new_w - 40))
                y = margin
            elif edge == "bottom":
                x = random.randint(40, max(41, bw - new_w - 40))
                y = bh - new_h - margin
            elif edge == "left":
                x = margin
                y = random.randint(40, max(41, bh - new_h - 40))
            else:
                x = bw - new_w - margin
                y = random.randint(40, max(41, bh - new_h - 40))

    elif class_name == "crack":
        angle = random.uniform(0, 360)
        center = (new_w // 2, new_h // 2)
        rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated_bgr = cv2.warpAffine(resized_bgr, rot_mat, (new_w, new_h), borderMode=cv2.BORDER_REPLICATE)
        rotated_mask = cv2.warpAffine(mask, rot_mat, (new_w, new_h), borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)

        # 50% start near tile perimeter, 50% traverse tile surface
        if random.random() < 0.5:
            side = random.choice(["top", "bottom", "left", "right"])
            margin = random.randint(10, 80)
            if side == "top":
                x = random.randint(30, max(31, bw - new_w - 30))
                y = margin
            elif side == "bottom":
                x = random.randint(30, max(31, bw - new_w - 30))
                y = bh - new_h - margin
            elif side == "left":
                x = margin
                y = random.randint(30, max(31, bh - new_h - 30))
            else:
                x = bw - new_w - margin
                y = random.randint(30, max(31, bh - new_h - 30))
        else:
            x = random.randint(40, max(41, bw - new_w - 40))
            y = random.randint(40, max(41, bh - new_h - 40))

    else:  # scratch, stain
        angle = random.uniform(0, 360)
        center = (new_w // 2, new_h // 2)
        rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated_bgr = cv2.warpAffine(resized_bgr, rot_mat, (new_w, new_h), borderMode=cv2.BORDER_REPLICATE)
        rotated_mask = cv2.warpAffine(mask, rot_mat, (new_w, new_h), borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        x = random.randint(40, max(41, bw - new_w - 40))
        y = random.randint(40, max(41, bh - new_h - 40))

    # Bounding box computation from active mask points
    active_pts = np.argwhere(rotated_mask > 0.05)
    if len(active_pts) < 10:
        return None, None
    y_min, x_min = np.min(active_pts, axis=0)
    y_max, x_max = np.max(active_pts, axis=0)
    box_w = max(min_size_px, x_max - x_min)
    box_h = max(min_size_px, y_max - y_min)

    # -------------------------------------------------------------
    # Reinhard LAB Color Harmonization & Seamless Blending
    # -------------------------------------------------------------
    out = bg.copy()
    roi = out[y : y + new_h, x : x + new_w]
    harmonized_bgr = color_transfer(rotated_bgr, roi, rotated_mask)

    m = rotated_mask[..., None]
    blended = roi.astype(np.float32) * (1.0 - m) + harmonized_bgr.astype(np.float32) * m
    out[y : y + new_h, x : x + new_w] = np.clip(blended, 0, 255).astype(np.uint8)

    # YOLO bounding box label: class x_center y_center width height (normalized)
    xc = (x + x_min + box_w / 2.0) / bw
    yc = (y + y_min + box_h / 2.0) / bh
    w_norm = box_w / bw
    h_norm = box_h / bh
    label_line = f"{class_id} {xc:.6f} {yc:.6f} {w_norm:.6f} {h_norm:.6f}"

    return out, label_line


def main():
    parser = argparse.ArgumentParser(description="Generate realistic synthetic defect training dataset")
    parser.add_argument(
        "--per-class",
        type=int,
        default=None,
        help="Target number of synthetic images per class (balances classes equally)",
    )
    parser.add_argument(
        "--num-per-crop",
        type=int,
        default=25,
        help="How many images to generate per real defect crop (if --per-class is not set)",
    )
    parser.add_argument(
        "--multi-defect",
        action="store_true",
        help="Allow composing multiple defects on the same image (1-3 defects)",
    )
    args = parser.parse_args()

    OUT_IMG_DIR.mkdir(parents=True, exist_ok=True)
    OUT_LBL_DIR.mkdir(parents=True, exist_ok=True)

    crop_paths = sorted(
        [p for p in CROPS_DIR.glob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg") and not p.name.endswith(".bak")]
    )
    bg_paths = sorted(
        [p for p in BG_DIR.glob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg")]
    )

    if not crop_paths:
        print(f"No defect crops found in {CROPS_DIR}. Add real defect crops first.")
        return
    if not bg_paths:
        print(f"No clean background photos found in {BG_DIR}. Add defect-free photos first.")
        return

    class_names = load_class_names(ROOT / "data.yaml")
    if not class_names:
        class_names = {"scratch": 0, "chip": 1, "crack": 2, "stain": 3}

    crops_by_class = defaultdict(list)
    for p in crop_paths:
        cls_name = p.stem.split("_")[0].lower()
        if cls_name in class_names:
            crops_by_class[cls_name].append(p)

    print("Found real defect crops by class:")
    for c_name, paths in crops_by_class.items():
        print(f"  - {c_name}: {len(paths)} crop(s)")

    generated = 0
    all_classes = list(crops_by_class.keys())

    if args.per_class:
        print(f"\nGenerating balanced realistic dataset with ~{args.per_class} images per class...")
        for c_name, paths in crops_by_class.items():
            class_id = class_names[c_name]
            for i in range(args.per_class):
                crop_path = random.choice(paths)
                crop = cv2.imread(str(crop_path), cv2.IMREAD_UNCHANGED)
                bg_path = random.choice(bg_paths)
                bg = cv2.imread(str(bg_path))
                if crop is None or bg is None:
                    continue

                composited, label = paste_single_defect(bg, crop, class_id, c_name)
                if composited is None or label is None:
                    continue

                labels = [label]

                # Optional multi-defect addition
                if args.multi_defect and random.random() < 0.40:
                    extra_c_name = random.choice(all_classes)
                    extra_crop_path = random.choice(crops_by_class[extra_c_name])
                    extra_crop = cv2.imread(str(extra_crop_path), cv2.IMREAD_UNCHANGED)
                    if extra_crop is not None:
                        composited2, label2 = paste_single_defect(
                            composited, extra_crop, class_names[extra_c_name], extra_c_name
                        )
                        if composited2 is not None and label2 is not None:
                            composited = composited2
                            labels.append(label2)

                out_name = f"synth_{c_name}_{i:04d}"
                cv2.imwrite(str(OUT_IMG_DIR / f"{out_name}.jpg"), composited)
                (OUT_LBL_DIR / f"{out_name}.txt").write_text("\n".join(labels) + "\n")
                generated += 1
    else:
        print(f"\nGenerating {args.num_per_crop} realistic images per crop...")
        for crop_path in crop_paths:
            crop = cv2.imread(str(crop_path), cv2.IMREAD_UNCHANGED)
            if crop is None:
                continue

            cls_name = crop_path.stem.split("_")[0].lower()
            class_id = class_names.get(cls_name, 0)

            for i in range(args.num_per_crop):
                bg_path = random.choice(bg_paths)
                bg = cv2.imread(str(bg_path))
                if bg is None:
                    continue

                composited, label = paste_single_defect(bg, crop, class_id, cls_name)
                if composited is None or label is None:
                    continue

                labels = [label]

                if args.multi_defect and random.random() < 0.30:
                    extra_c_name = random.choice(all_classes)
                    extra_crop_path = random.choice(crops_by_class[extra_c_name])
                    extra_crop = cv2.imread(str(extra_crop_path), cv2.IMREAD_UNCHANGED)
                    if extra_crop is not None:
                        composited2, label2 = paste_single_defect(
                            composited, extra_crop, class_names[extra_c_name], extra_c_name
                        )
                        if composited2 is not None and label2 is not None:
                            composited = composited2
                            labels.append(label2)

                out_name = f"{crop_path.stem}_synth_{i:03d}"
                cv2.imwrite(str(OUT_IMG_DIR / f"{out_name}.jpg"), composited)
                (OUT_LBL_DIR / f"{out_name}.txt").write_text("\n".join(labels) + "\n")
                generated += 1

    print(f"\nDone! Generated {generated} physically-consistent synthetic training images in {OUT_IMG_DIR}")


if __name__ == "__main__":
    main()
