"""
Counts how many labeled defect instances exist per class, across your
whole dataset. Run this to check for class imbalance — a common cause
of one class (e.g. stain) getting misclassified as another (e.g. chip).

Usage:
    python check_dataset_balance.py
"""
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
LABEL_DIRS = [ROOT / "dataset" / "labels" / "train", ROOT / "dataset" / "labels" / "val"]


def load_class_names() -> dict:
    with open(ROOT / "data.yaml") as f:
        cfg = yaml.safe_load(f)
    names = cfg["names"]
    if isinstance(names, dict):
        return {int(k): v for k, v in names.items()}
    return {i: n for i, n in enumerate(names)}


def main():
    names = load_class_names()
    box_counts = Counter()
    image_counts = Counter()  # images that contain at least one box of this class
    total_label_files = 0

    for d in LABEL_DIRS:
        if not d.exists():
            continue
        for txt in d.glob("*.txt"):
            total_label_files += 1
            classes_in_this_file = set()
            for line in txt.read_text().splitlines():
                line = line.strip()
                if not line:
                    continue
                cls_id = int(line.split()[0])
                box_counts[cls_id] += 1
                classes_in_this_file.add(cls_id)
            for c in classes_in_this_file:
                image_counts[c] += 1

    print(f"Total labeled files found: {total_label_files}\n")
    print(f"{'Class':<15}{'Box count':<12}{'Images containing it':<22}")
    for cls_id in sorted(names):
        name = names[cls_id]
        print(f"{name:<15}{box_counts.get(cls_id, 0):<12}{image_counts.get(cls_id, 0):<22}")

    if box_counts:
        counted_classes = [box_counts.get(c, 0) for c in names]
        nonzero = [c for c in counted_classes if c > 0]
        if nonzero and len(nonzero) == len(names):
            ratio = max(nonzero) / min(nonzero)
            if ratio > 3:
                print(
                    f"\nWarning: your classes are imbalanced ({ratio:.1f}x difference "
                    "between the most and least common). This is a common cause of "
                    "the smaller class getting misclassified as the bigger one. "
                    "Add more real examples of the underrepresented class, or "
                    "generate more synthetic copies specifically for it "
                    "(python synthetic_augment.py --class-name <name> --num-per-crop 50)."
                )
        elif len(nonzero) < len(names):
            missing = [names[c] for c in names if box_counts.get(c, 0) == 0]
            print(f"\nWarning: no labeled examples at all for: {', '.join(missing)}")


if __name__ == "__main__":
    main()
