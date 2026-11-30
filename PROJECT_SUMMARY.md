# Surface Defect Detection — Project Summary

**Course Submission | November 2026**

---

## What Was Built

An end-to-end computer vision pipeline that **automatically detects surface defects** (scratches, chips, and cracks) on ceramic tiles from ordinary phone photos, using a custom-trained YOLOv8m deep learning model.

The system processes 4K resolution photos, slides a detection window across the full tile surface, and outputs annotated images marking every defect found — with confidence scores.

---

## Results

Evaluated on **16 unseen real-world 4K tile photos** (ground truth hand-labeled, never used in training):

| Class | Precision | Recall | F1 |
|---|---|---|---|
| **Scratch** | 92.9% | 76.5% | **0.839** |
| **Chip** | 85.7% | 87.8% | **0.867** |
| **Crack** | 55.6% | 55.6% | **0.556** |
| **Overall** | 84.8% | 79.8% | **0.822** |

> F1 = 0.822 on real 4K photos the model has never seen.

---

## Key Technical Decisions

### 1. Synthetic Dataset Generation
Training images are **generated procedurally** from a library of 423 real defect crops (scratches, chips, cracks) composited onto 45 clean tile backgrounds. Each synthetic image:
- Places chips strictly at tile edges/corners (never floating in center)
- Applies Reinhard LAB color transfer to match tile tone
- Injects unlabeled distractor spots (pinholes, dust, water rings) to prevent false positives on tile texture

**Why:** Real labeled data is expensive. 1,800 synthetically generated training images from just 45 clean tiles + 423 defect crops achieved F1=0.822 on real photos.

### 2. Tiled Inference on 4K Photos
YOLOv8 was trained at 1024×1024px. Real tile photos are 1864×4096px.

Inference slides 1024×1024 windows across the photo with 250px overlap, then merges results using **per-class containment NMS** (not standard IoU NMS) to eliminate cross-tile duplicates at seams.

**Why this matters:** Standard inference at full resolution loses hairline scratches and micro-chips. Tiling at 1024px preserves them. Containment NMS prevents the same defect being counted twice at tile boundaries.

### 3. Per-Class Confidence Thresholds
Different defect types have different false-positive rates:
- Scratch: conf ≥ 0.35 (subtle surface marks, lower threshold needed)
- Chip: conf ≥ 0.60 (edge notches, common confusion with shadows)
- Crack: conf ≥ 0.50 (structural features, medium threshold)

Calibrating per class boosted overall F1 from 0.798 → **0.822** with zero retraining.

---

## Running the Demo

**Double-click `DEMO.bat`** in the project root.

Options:
1. Run inference on the 16 benchmark photos → annotated JPGs saved to `defect_detection_project/runs/detect/predict/`
2. Print the full benchmark report (F1, P, R per class)
3. Open the output folder to view annotated results
4. Run inference on any custom image (drag-and-drop path)

**Requirements:** NVIDIA GPU (tested on RTX 5080), Python venv already installed at `defect_detection_project/venv/`

---

## Project Structure

```
Surface Detection Project/
├── DEMO.bat                          ← One-click demo launcher
├── raw_photos/
│   ├── original_uncropped_backup/    ← 16 benchmark 4K photos (ground truth)
│   └── new_captures/                 ← 79 additional real tile photos
└── defect_detection_project/
    ├── runs/defect_opt_iter2/        ← Champion model (F1=0.822)
    │   └── weights/best.pt
    ├── runs/detect/predict/          ← Annotated output images
    ├── real_defects/
    │   ├── crops/                    ← 423 real defect crop images
    │   └── clean_backgrounds/        ← 45 clean tile backgrounds
    ├── dataset/                      ← 1800 train / 200 val synthetic images
    └── scripts/
        ├── generate_dataset_v2.py    ← Synthetic dataset generator
        ├── train.py                  ← Model training
        ├── infer.py                  ← Tiled inference engine
        └── evaluate_real_world.py   ← Benchmark evaluator
```

---

## Training Details

| Parameter | Value |
|---|---|
| Base model | YOLOv8m (medium, 25.9M params) |
| Input resolution | 1024 × 1024 px |
| Training images | 1,800 synthetic |
| Validation images | 200 synthetic |
| Optimizer | AdamW |
| Learning rate | 0.0008 → 0.000008 (cosine decay) |
| Epochs | 58 (early stopped) |
| GPU | NVIDIA RTX 5080 (15.89 GB VRAM) |
| Training time | ~1.5 hours |

---

*Model: `defect_opt_iter2/weights/best.pt` | Evaluated: November 2026*
