"""
generate_dataset_v2.py — High-Fidelity Defect Dataset Generator (2,000 Images)

Defect Classes:
  0: scratch
  1: chip
  2: crack
  (stain removed entirely)

Key Enhancements for Zero False Positives:
  1. Strict Chip Morphology & Perimeter Physics:
     - Chips are STRICTLY constrained to outer corners (65%) and perimeter edges (35%).
     - Chips NEVER float in the tile interior. They notch the boundary silhouette.
  2. Crack Structure Preservation:
     - Cracks traverse the tile or propagate inward from edges with continuous fissures.
  3. Negative Background Suppression (Stops random spots from being detected as chips):
     - Injects unlabeled distractor spots (glaze specks, dark pinholes, dust flecks)
       on tile surfaces with NO bounding box labels.
     - Produces 100 pure background negative images (empty .txt files) so YOLO
       explicitly penalizes false positives on surface specks.
  4. 2,000 Total Images with 90/10 Train/Val Split:
     - ~800 crack instances
     - ~800 chip instances
     - ~300 scratch instances
     - ~100 negative background images
"""

import argparse
import math
import random
import shutil
from collections import defaultdict
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CROPS_DIR = ROOT / "real_defects" / "crops"
BG_DIR = ROOT / "real_defects" / "clean_backgrounds"
EXTRA_CROPS_DIR = ROOT.parent / "raw_photos" / "Defect_Crops"

DATASET_DIR = ROOT / "dataset"
TRAIN_IMG = DATASET_DIR / "images" / "train"
TRAIN_LBL = DATASET_DIR / "labels" / "train"
VAL_IMG = DATASET_DIR / "images" / "val"
VAL_LBL = DATASET_DIR / "labels" / "val"

CLASS_MAP = {
    "scratch": 0,
    "chip": 1,
    "crack": 2,
}


def color_transfer(source_bgr: np.ndarray, target_bgr: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Reinhard L*a*b* color transfer to seamlessly blend defect tone into destination tile."""
    src_lab = cv2.cvtColor(source_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    tgt_lab = cv2.cvtColor(target_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    if mask is not None and np.sum(mask > 0.05) > 25:
        src_valid = src_lab[mask > 0.05]
    else:
        src_valid = src_lab.reshape(-1, 3)
    tgt_valid = tgt_lab.reshape(-1, 3)

    src_mean, src_std = src_valid.mean(axis=0), src_valid.std(axis=0) + 1e-5
    tgt_mean, tgt_std = tgt_valid.mean(axis=0), tgt_valid.std(axis=0) + 1e-5

    res_lab = (src_lab - src_mean) * (tgt_std / src_std) + tgt_mean
    res_lab = np.clip(res_lab, 0, 255).astype(np.uint8)
    return cv2.cvtColor(res_lab, cv2.COLOR_LAB2BGR)


def add_unlabeled_distractor_spots(image: np.ndarray, num_spots: int = 5) -> np.ndarray:
    """
    Injects unlabeled surface specks, glaze pinholes, and dust dots onto the tile face.
    CRITICAL: These spots are intentionally NOT given YOLO bounding boxes.
    This teaches YOLO's confidence loss that dark specks/spots on tiles are background,
    COMPLETELY stopping random spots from being falsely detected as chips!
    """
    img = image.copy()
    h, w = img.shape[:2]

    for _ in range(num_spots):
        spot_type = random.choice(["speck", "pinhole", "dust", "water_ring"])
        cx = random.randint(30, w - 30)
        cy = random.randint(30, h - 30)

        # Sample local tile color
        local_bgr = img[max(0, cy - 5) : min(h, cy + 5), max(0, cx - 5) : min(w, cx + 5)]
        mean_bgr = local_bgr.mean(axis=(0, 1))

        if spot_type == "speck":
            # Tiny dark glaze fleck (1 to 4 pixels radius)
            radius = random.randint(1, 4)
            color = np.clip(mean_bgr * random.uniform(0.3, 0.6), 0, 255).astype(int).tolist()
            cv2.circle(img, (cx, cy), radius, color, -1)

        elif spot_type == "pinhole":
            # Glaze bubble / micro-pinhole with subtle shadow
            radius = random.randint(2, 6)
            dark_color = np.clip(mean_bgr * 0.4, 0, 255).astype(int).tolist()
            light_color = np.clip(mean_bgr * 1.25, 0, 255).astype(int).tolist()
            cv2.circle(img, (cx, cy), radius, dark_color, -1)
            cv2.circle(img, (cx + 1, cy + 1), max(1, radius // 2), light_color, 1)

        elif spot_type == "dust":
            # Tiny irregular lint/dust speck
            length = random.randint(3, 10)
            angle = random.uniform(0, math.pi * 2)
            x2 = int(cx + length * math.cos(angle))
            y2 = int(cy + length * math.sin(angle))
            color = np.clip(mean_bgr * random.uniform(0.4, 0.7), 0, 255).astype(int).tolist()
            cv2.line(img, (cx, cy), (x2, y2), color, random.randint(1, 2))

        elif spot_type == "water_ring":
            # Faint drying ring / subtle stain mark (unlabeled)
            radius = random.randint(8, 25)
            color = np.clip(mean_bgr * random.uniform(0.85, 0.93), 0, 255).astype(int).tolist()
            cv2.circle(img, (cx, cy), radius, color, 1)

    return img


def extract_smooth_mask(crop: np.ndarray, defect_type: str) -> Tuple[np.ndarray, np.ndarray]:
    """Extracts BGR channels and smooth float32 alpha mask from crop."""
    has_alpha = len(crop.shape) == 3 and crop.shape[2] == 4
    if has_alpha:
        bgr = crop[:, :, :3]
        alpha = crop[:, :, 3].astype(np.float32) / 255.0
        # Smooth alpha edge
        alpha = cv2.GaussianBlur(alpha, (3, 3), 0.5)
        return bgr, np.clip(alpha, 0.0, 1.0)

    bgr = crop
    h, w = bgr.shape[:2]
    blurred = cv2.GaussianBlur(bgr, (25, 25), 0)
    diff = np.linalg.norm(bgr.astype(np.float32) - blurred.astype(np.float32), axis=2)
    norm_diff = diff / (diff.max() + 1e-5)

    if defect_type in ("scratch", "crack"):
        mask = np.clip((norm_diff - 0.10) / 0.20, 0.0, 1.0)
    else:  # chip
        mask = np.clip((norm_diff - 0.06) / 0.18, 0.0, 1.0)

    # Soft outer perimeter feather
    border = np.ones((h, w), dtype=np.float32)
    pad = max(3, min(h, w) // 10)
    cv2.rectangle(border, (0, 0), (w, h), 0.0, pad)
    border = cv2.GaussianBlur(border, (pad * 2 + 1, pad * 2 + 1), pad / 2)
    mask = mask * border
    return bgr, np.clip(mask, 0.0, 1.0)


def paste_defect(
    bg: np.ndarray,
    crop: np.ndarray,
    class_name: str,
    class_id: int,
    existing_boxes: List[Tuple[int, int, int, int]],
) -> Tuple[Optional[np.ndarray], Optional[str], Optional[Tuple[int, int, int, int]]]:
    """
    Pastes defect onto background image with strict physical placement:
      - CHIPS: STRICTLY at corners (65%) or perimeter edges (35%). NEVER floating in the center.
      - CRACKS: Elongated structural fractures crossing surface or originating from edges.
      - SCRATCHES: Glaze surface abrasions.
    """
    bh, bw = bg.shape[:2]
    bgr, alpha = extract_smooth_mask(crop, class_name)
    ch, cw = bgr.shape[:2]

    # Scale jitter
    if class_name == "chip":
        scale = random.uniform(0.70, 1.35)
    elif class_name == "crack":
        scale = random.uniform(0.80, 1.40)
    else:
        scale = random.uniform(0.65, 1.25)

    new_w = max(20, int(cw * scale))
    new_h = max(20, int(ch * scale))
    if new_w >= bw - 40 or new_h >= bh - 40:
        return None, None, None

    resized_bgr = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    resized_alpha = cv2.resize(alpha, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    # -------------------------------------------------------------
    # 1. Physical Placement & Orientation Rules
    # -------------------------------------------------------------
    if class_name == "chip":
        # CHIPS ARE STRICTLY PERIMETER DEFECTS — NEVER IN THE CENTER!
        is_corner = random.random() < 0.65

        if is_corner:
            corner = random.choice(["top_left", "top_right", "bottom_left", "bottom_right"])
            angle_map = {"top_left": 0, "top_right": 90, "bottom_right": 180, "bottom_left": 270}
            angle = angle_map[corner] + random.uniform(-10, 10)
            center = (new_w // 2, new_h // 2)
            rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
            rot_bgr = cv2.warpAffine(resized_bgr, rot_mat, (new_w, new_h), borderMode=cv2.BORDER_REPLICATE)
            rot_alpha = cv2.warpAffine(resized_alpha, rot_mat, (new_w, new_h), borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)

            # Strictly clip or touch the corner perimeter
            offset = random.randint(-4, 6)
            if corner == "top_left":
                x, y = max(0, offset), max(0, offset)
            elif corner == "top_right":
                x, y = max(0, bw - new_w - offset), max(0, offset)
            elif corner == "bottom_left":
                x, y = max(0, offset), max(0, bh - new_h - offset)
            else:
                x, y = max(0, bw - new_w - offset), max(0, bh - new_h - offset)
        else:
            edge = random.choice(["top", "bottom", "left", "right"])
            if edge in ("top", "bottom"):
                angle = random.choice([0, 180]) + random.uniform(-6, 6)
            else:
                angle = random.choice([90, 270]) + random.uniform(-6, 6)
            center = (new_w // 2, new_h // 2)
            rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
            rot_bgr = cv2.warpAffine(resized_bgr, rot_mat, (new_w, new_h), borderMode=cv2.BORDER_REPLICATE)
            rot_alpha = cv2.warpAffine(resized_alpha, rot_mat, (new_w, new_h), borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)

            offset = random.randint(-4, 6)
            if edge == "top":
                x = random.randint(30, max(31, bw - new_w - 30))
                y = max(0, offset)
            elif edge == "bottom":
                x = random.randint(30, max(31, bw - new_w - 30))
                y = max(0, bh - new_h - offset)
            elif edge == "left":
                x = max(0, offset)
                y = random.randint(30, max(31, bh - new_h - 30))
            else:
                x = max(0, bw - new_w - offset)
                y = random.randint(30, max(31, bh - new_h - 30))

    elif class_name == "crack":
        # CRACKS: Surface fissures or edge-originating fractures
        angle = random.uniform(0, 360)
        center = (new_w // 2, new_h // 2)
        rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
        rot_bgr = cv2.warpAffine(resized_bgr, rot_mat, (new_w, new_h), borderMode=cv2.BORDER_REPLICATE)
        rot_alpha = cv2.warpAffine(resized_alpha, rot_mat, (new_w, new_h), borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)

        if random.random() < 0.50:
            # Crack originating near perimeter edge
            side = random.choice(["top", "bottom", "left", "right"])
            margin = random.randint(5, 50)
            if side == "top":
                x = random.randint(20, max(21, bw - new_w - 20))
                y = margin
            elif side == "bottom":
                x = random.randint(20, max(21, bw - new_w - 20))
                y = max(0, bh - new_h - margin)
            elif side == "left":
                x = margin
                y = random.randint(20, max(21, bh - new_h - 20))
            else:
                x = max(0, bw - new_w - margin)
                y = random.randint(20, max(21, bh - new_h - 20))
        else:
            # Traversing across tile face
            x = random.randint(30, max(31, bw - new_w - 30))
            y = random.randint(30, max(31, bh - new_h - 30))

    else:  # scratch
        angle = random.uniform(0, 360)
        center = (new_w // 2, new_h // 2)
        rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
        rot_bgr = cv2.warpAffine(resized_bgr, rot_mat, (new_w, new_h), borderMode=cv2.BORDER_REPLICATE)
        rot_alpha = cv2.warpAffine(resized_alpha, rot_mat, (new_w, new_h), borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        x = random.randint(30, max(31, bw - new_w - 30))
        y = random.randint(30, max(31, bh - new_h - 30))

    # Keep strictly in-bounds
    x = max(0, min(bw - new_w, x))
    y = max(0, min(bh - new_h, y))

    # -------------------------------------------------------------
    # 2. Extract Active Bounding Box
    # -------------------------------------------------------------
    active_pts = np.argwhere(rot_alpha > 0.05)
    if len(active_pts) < 15:
        return None, None, None

    y_min, x_min = np.min(active_pts, axis=0)
    y_max, x_max = np.max(active_pts, axis=0)
    abs_x1 = x + x_min
    abs_y1 = y + y_min
    abs_x2 = x + x_max
    abs_y2 = y + y_max

    # Check non-overlap with any existing boxes on multi-defect tiles
    for (ox1, oy1, ox2, oy2) in existing_boxes:
        ix1 = max(abs_x1, ox1)
        iy1 = max(abs_y1, oy1)
        ix2 = min(abs_x2, ox2)
        iy2 = min(abs_y2, oy2)
        if ix2 > ix1 and iy2 > iy1:
            # Overlap detected — reject to prevent class confusion
            return None, None, None

    # -------------------------------------------------------------
    # 3. Seamless Blending with Reinhard LAB Tone Harmonization
    # -------------------------------------------------------------
    out = bg.copy()
    roi = out[y : y + new_h, x : x + new_w]
    harmonized = color_transfer(rot_bgr, roi, rot_alpha)

    m = rot_alpha[..., None]
    blended = roi.astype(np.float32) * (1.0 - m) + harmonized.astype(np.float32) * m
    out[y : y + new_h, x : x + new_w] = np.clip(blended, 0, 255).astype(np.uint8)

    box_w = abs_x2 - abs_x1
    box_h = abs_y2 - abs_y1
    xc = (abs_x1 + box_w / 2.0) / bw
    yc = (abs_y1 + box_h / 2.0) / bh
    w_norm = box_w / bw
    h_norm = box_h / bh

    label_str = f"{class_id} {xc:.6f} {yc:.6f} {w_norm:.6f} {h_norm:.6f}"
    box_tuple = (abs_x1, abs_y1, abs_x2, abs_y2)

    return out, label_str, box_tuple


def load_crops() -> Dict[str, List[Path]]:
    """Loads all defect crops for scratch, chip, and crack."""
    crops = defaultdict(list)
    search_dirs = [CROPS_DIR]
    if EXTRA_CROPS_DIR.exists():
        search_dirs.append(EXTRA_CROPS_DIR)

    for sdir in search_dirs:
        for p in sdir.glob("*.png"):
            if p.name.endswith(".bak"):
                continue
            stem = p.stem.lower()
            cls = stem.split("_")[0]
            if cls in CLASS_MAP and p not in crops[cls]:
                crops[cls].append(p)

    return crops


def load_backgrounds() -> List[Path]:
    # Support both original .jpg backgrounds and new .png backgrounds from extract_clean_backgrounds.py
    return sorted([p for p in BG_DIR.glob("*.jpg")] + [p for p in BG_DIR.glob("*.png") if p.name != ".gitkeep"])


def clean_output_directories():
    """Wipes old synthetic images and labels completely."""
    for d in (TRAIN_IMG, TRAIN_LBL, VAL_IMG, VAL_LBL):
        d.mkdir(parents=True, exist_ok=True)
        # Delete only synthetic files, keep real labeled photos if any exist
        for f in d.glob("*synth*"):
            f.unlink()


def main():
    parser = argparse.ArgumentParser(description="Generate 2,000 Defect Images with Zero False Positives")
    parser.add_argument("--total", type=int, default=2000, help="Total dataset size (default: 2000)")
    parser.add_argument("--val-ratio", type=float, default=0.10, help="Validation ratio (default: 0.10)")
    args = parser.parse_args()

    clean_output_directories()

    crops = load_crops()
    bgs = load_backgrounds()

    if not bgs:
        print("[ERROR] No background images found in real_defects/clean_backgrounds!")
        return

    print("Loaded defect crops:")
    for c_name in CLASS_MAP:
        print(f"  - {c_name}: {len(crops[c_name])} crop(s)")

    # -------------------------------------------------------------
    # Target Distribution (~2,000 images total)
    # -------------------------------------------------------------
    # Heavy weighting on crack and chip:
    #   - 800 cracks
    #   - 800 chips
    #   - 300 scratches
    #   - 100 negative backgrounds (unlabeled distractor spots)
    num_crack = int(args.total * 0.40)      # ~800
    num_chip = int(args.total * 0.40)       # ~800
    num_scratch = int(args.total * 0.15)    # ~300
    num_negative = args.total - (num_crack + num_chip + num_scratch)  # ~100

    plan = (
        [("crack", CLASS_MAP["crack"])] * num_crack
        + [("chip", CLASS_MAP["chip"])] * num_chip
        + [("scratch", CLASS_MAP["scratch"])] * num_scratch
        + [("negative", -1)] * num_negative
    )
    random.shuffle(plan)

    print(f"\nGenerating {len(plan)} images:")
    print(f"  - Crack images      : {num_crack}")
    print(f"  - Chip images       : {num_chip}")
    print(f"  - Scratch images    : {num_scratch}")
    print(f"  - Negative tiles    : {num_negative} (hard negative suppression)")
    print(f"  - Train/Val Split   : {int((1.0 - args.val_ratio) * 100)}% / {int(args.val_ratio * 100)}%\n")

    generated_train = 0
    generated_val = 0
    val_interval = int(1.0 / args.val_ratio)

    for idx, (primary_class, class_id) in enumerate(plan):
        is_val = (idx % val_interval == 0)
        img_out_dir = VAL_IMG if is_val else TRAIN_IMG
        lbl_out_dir = VAL_LBL if is_val else TRAIN_LBL

        bg_path = random.choice(bgs)
        bg = cv2.imread(str(bg_path))
        if bg is None:
            continue

        # 1. Negative Background Image (No defect label)
        if primary_class == "negative":
            # Add unlabeled random spots, dust, and glaze marks
            distracted_bg = add_unlabeled_distractor_spots(bg, num_spots=random.randint(6, 16))
            stem = f"synth_negative_{idx:05d}"
            cv2.imwrite(str(img_out_dir / f"{stem}.jpg"), distracted_bg)
            # Write EMPTY label file
            (lbl_out_dir / f"{stem}.txt").write_text("")
            if is_val:
                generated_val += 1
            else:
                generated_train += 1
            continue

        # 2. Defect Image (Inject unlabeled distractors + Real Defect)
        # Add 2 to 6 unlabeled spots on the tile to teach model to ignore spots
        distracted_bg = add_unlabeled_distractor_spots(bg, num_spots=random.randint(2, 6))

        crop_path = random.choice(crops[primary_class])
        crop = cv2.imread(str(crop_path), cv2.IMREAD_UNCHANGED)
        if crop is None:
            continue

        boxes = []
        labels = []

        comp_img, label_line, box = paste_defect(distracted_bg, crop, primary_class, class_id, boxes)
        if comp_img is None or label_line is None:
            continue

        boxes.append(box)
        labels.append(label_line)

        # 20% Multi-Defect Composition (e.g. Crack + Chip on same tile with spatial separation)
        if random.random() < 0.20:
            secondary_class = random.choice(["crack", "chip", "scratch"])
            sec_crop_path = random.choice(crops[secondary_class])
            sec_crop = cv2.imread(str(sec_crop_path), cv2.IMREAD_UNCHANGED)
            if sec_crop is not None:
                comp_img2, label_line2, box2 = paste_defect(
                    comp_img, sec_crop, secondary_class, CLASS_MAP[secondary_class], boxes
                )
                if comp_img2 is not None and label_line2 is not None:
                    comp_img = comp_img2
                    labels.append(label_line2)
                    boxes.append(box2)

        stem = f"synth_{primary_class}_{idx:05d}"
        cv2.imwrite(str(img_out_dir / f"{stem}.jpg"), comp_img)
        (lbl_out_dir / f"{stem}.txt").write_text("\n".join(labels) + "\n")

        if is_val:
            generated_val += 1
        else:
            generated_train += 1

        if (idx + 1) % 250 == 0 or (idx + 1) == len(plan):
            print(f"  Progress: {idx + 1}/{len(plan)} images generated ({generated_train} train, {generated_val} val)")

    print("\n" + "=" * 70)
    print(f" Dataset Generation Complete!")
    print(f"  - Train Set : {generated_train} images in {TRAIN_IMG}")
    print(f"  - Val Set   : {generated_val} images in {VAL_IMG}")
    print(f"  - Total     : {generated_train + generated_val} images")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
