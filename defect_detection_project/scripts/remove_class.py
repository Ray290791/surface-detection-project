"""
Removes a defect class entirely from the project: updates data.yaml,
renumbers the remaining classes to stay contiguous (0, 1, 2, ...),
rewrites every label file in dataset/labels/{train,val} to drop or
remap boxes, deletes any image+label pair left with zero boxes, and
removes matching crop files from real_defects/crops/.

Use this when you want to drop a defect type entirely -- e.g. because
you can't get back into the labeling website to fix it there. Shows a
preview of exactly what will change before touching any files.

Usage:
    python remove_class.py --class-name discoloration
"""
import argparse
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
LABEL_DIRS = [ROOT / "dataset" / "labels" / "train", ROOT / "dataset" / "labels" / "val"]
IMAGE_DIRS = {
    ROOT / "dataset" / "labels" / "train": ROOT / "dataset" / "images" / "train",
    ROOT / "dataset" / "labels" / "val": ROOT / "dataset" / "images" / "val",
}
IMG_EXTS = (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG")
CROPS_DIR = ROOT / "real_defects" / "crops"
DATA_YAML = ROOT / "data.yaml"


def load_names():
    with open(DATA_YAML) as f:
        cfg = yaml.safe_load(f)
    names = cfg["names"]
    if isinstance(names, list):
        names = {i: n for i, n in enumerate(names)}
    else:
        names = {int(k): v for k, v in names.items()}
    return cfg, names


def find_image(image_dir, stem):
    for ext in IMG_EXTS:
        p = image_dir / (stem + ext)
        if p.exists():
            return p
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--class-name", required=True, help="Exact class name to remove, e.g. discoloration")
    args = parser.parse_args()

    cfg, names = load_names()

    target_id = next((cid for cid, cname in names.items() if cname == args.class_name), None)
    if target_id is None:
        print(f"'{args.class_name}' not found. Current classes: {list(names.values())}")
        return

    # Build remap: classes above the removed one shift down by 1 to stay contiguous
    remap, new_names, next_id = {}, {}, 0
    for cid in sorted(names):
        if cid == target_id:
            continue
        remap[cid] = next_id
        new_names[next_id] = names[cid]
        next_id += 1

    # --- Dry pass: figure out what would happen, without touching anything ---
    to_delete_pairs, to_edit = [], []
    for label_dir in LABEL_DIRS:
        if not label_dir.exists():
            continue
        image_dir = IMAGE_DIRS[label_dir]
        for txt in label_dir.glob("*.txt"):
            lines = [l.strip() for l in txt.read_text().splitlines() if l.strip()]
            remaining = [l for l in lines if int(l.split()[0]) != target_id]
            if not remaining:
                to_delete_pairs.append((txt, find_image(image_dir, txt.stem)))
            elif len(remaining) != len(lines):
                to_edit.append(txt)

    crop_files = list(CROPS_DIR.glob(f"{args.class_name}_*")) if CROPS_DIR.exists() else []

    print(f"Removing class '{args.class_name}' (currently id {target_id}).")
    print(f"New class list will be: {list(new_names.values())}\n")
    print("This will:")
    print(f"  - Delete {len(to_delete_pairs)} image+label pair(s) that only had '{args.class_name}'")
    print(f"  - Edit {len(to_edit)} label file(s) that also have other defects on them")
    print(f"  - Delete {len(crop_files)} crop file(s) for '{args.class_name}' from real_defects/crops/")
    print("  - Rewrite data.yaml with renumbered classes")

    if input("\nType 'yes' to proceed: ").strip().lower() != "yes":
        print("Cancelled — nothing changed.")
        return

    # --- Apply pass ---
    for txt, img in to_delete_pairs:
        txt.unlink()
        if img:
            img.unlink()

    for txt in to_edit:
        lines = [l.strip() for l in txt.read_text().splitlines() if l.strip()]
        new_lines = []
        for l in lines:
            parts = l.split()
            cid = int(parts[0])
            if cid == target_id:
                continue
            parts[0] = str(remap[cid])
            new_lines.append(" ".join(parts))
        txt.write_text("\n".join(new_lines) + "\n")

    for crop in crop_files:
        crop.unlink()

    yaml_lines = [
        "# YOLOv8 dataset config",
        "# Paths are relative to this file's location.",
        f"path: {cfg.get('path', './dataset')}",
        f"train: {cfg.get('train', 'images/train')}",
        f"val: {cfg.get('val', 'images/val')}",
        "",
        "names:",
    ]
    for cid in sorted(new_names):
        yaml_lines.append(f"  {cid}: {new_names[cid]}")
    DATA_YAML.write_text("\n".join(yaml_lines) + "\n")

    print(f"\nDone. {len(to_delete_pairs)} pairs deleted, {len(to_edit)} files edited, "
          f"{len(crop_files)} crop(s) removed, data.yaml updated.")
    print("Recommended next: python check_dataset_balance.py to confirm, then retrain.")


if __name__ == "__main__":
    main()
