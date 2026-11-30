# High-Precision Surface Defect Detection

An industrial vision pipeline for real-time detection and localization of surface defects (scratches, edge chips, cracks) on manufactured tiles and planar materials using YOLOv8 architectures at high resolution.

---

## 1. Defect Taxonomy

The detector recognizes three primary physical defect classes:

| Class ID | Defect Name | Visual Characteristics & Morphology |
| :---: | :--- | :--- |
| **0** | **Scratch** | Linear surface abrasions, micro-grooves, and directional scratches across the glaze. |
| **1** | **Chip** | Material loss, edge notches, and corner fractures along tile perimeters and boundary silhouettes. |
| **2** | **Crack** | Structural fissures, hairline fractures, and stress breaks propagating across or inward from edges. |

*(Note: The previous `stain` class was deprecated to eliminate false positives caused by natural tile glaze variations and shadows).*

---

## 2. Directory Structure

```text
defect_detection_project/
├── data.yaml                     # YOLOv8 dataset configuration (classes, paths)
├── data_resolved.yaml            # Machine-specific absolute path dataset descriptor
├── requirements.txt              # Python runtime dependencies
├── dataset/
│   ├── images/
│   │   ├── train/                # Training images (synthetic + real-augmented)
│   │   └── val/                  # Validation benchmark images
│   └── labels/
│       ├── train/                # YOLO format bounding box annotations
│       └── val/
├── real_defects/
│   ├── clean_backgrounds/       # Defect-free surface images used for synthesis
│   └── crops/                    # Isolated defect crops extracted from physical samples
├── scripts/
│   ├── train.py                  # High-resolution (1024px) YOLO training script
│   ├── infer.py                  # Real-time full-frame & patch-based tiled inference
│   ├── generate_dataset_v2.py    # Physics-constrained synthetic defect generator
│   ├── synthetic_augment.py      # Base defect compositor with color transfer
│   ├── check_dataset_balance.py  # Class instance & image count balance auditor
│   ├── auto_mask_crop.py         # Automated contour extraction for defect crops
│   └── find_camera_index.py      # Device index probe for connected camera feeds
├── runs/                         # Model checkpoints, evaluation curves, and prediction outputs
└── run_inference.bat             # Windows launcher for live camera or batch inference
```

---

## 3. Core Pipelines

### A. Training (`scripts/train.py`)
Optimized for high-VRAM NVIDIA RTX GPUs with automatic fallback:
* **Resolution:** $1024 \times 1024$ native input resolution to preserve microscopic hairline cracks and edge notches.
* **Architecture:** `yolov8s.pt` (Small, 11.2M params) or `yolov8m.pt` (Medium, 25.9M params).
* **Optimization:** AdamW optimizer with Cosine Learning Rate decay (`cos_lr=True`) down to 1% of initial learning rate.
* **Late Mosaic Suppression:** Mosaic augmentation is disabled during final 15 epochs (`close_mosaic=15`) to converge on pristine edge geometry.
* **RAM Caching:** Dataset cached in system RAM (`cache='ram'`) for zero-latency GPU dataloading.

```bash
# Recommended high-accuracy run
python scripts/train.py --model yolov8m.pt --epochs 150 --imgsz 1024
```

### B. Inference & Inspection (`scripts/infer.py`)
Supports full-frame detection, live streams, and high-resolution tiled inspection:
* **Patch-Based Tiled Inference:** Slices 4K / high-resolution images into overlapping $1024 \times 1024$ tiles, applies model prediction, and merges overlapping boxes via Non-Maximum Suppression (NMS). Prevents small defects from being destroyed by downsampling.
* **Calibrated Geometric Filters:** Validates chips by physical extent (`max(w,h) >= 20px`, `min(w,h) >= 8px`) and applies class-specific confidence thresholds ($0.35$ scratch, $0.55\text{--}0.60$ chip, $0.50$ crack) to eliminate false alarms from dust and glaze flecks.
* **Live Camera Stream:** Direct inspection from USB webcams, smartphones (DroidCam/Iriun), or RTSP streams.

```bash
# High-accuracy tiled inference on an image or directory
python scripts/infer.py --weights runs/defect_opt_iter2/weights/best.pt --source path/to/image.jpg --save

# Live stream inspection
python scripts/infer.py --weights runs/defect_opt_iter2/weights/best.pt --source 0
```

---

## 4. One-Click Windows Launchers (Visible Desktop Windows)

For complete transparency and real-time visibility, all operations can be run via standalone Windows batch launchers that open directly on your desktop:

| Launcher File | What It Does |
| :--- | :--- |
| **`train_on_rtx_gpu.bat`** | Opens a live training terminal displaying real-time epochs, loss curves, VRAM, and validation tables. |
| **`run_inference.bat`** | Interactive menu to test models on 4K photos or launch the real-time camera inspection window. |
| **`run_auto_annotate.bat`** | Runs AI auto-annotation over `raw_photos/new_captures/` and saves visual inspection previews. |
| **`run_ingest_and_train.bat`** | 1-click end-to-end ingestion: moves verified photos, extracts defect crops, regenerates dataset, and trains in a visible window. |

---

## 5. Active Champion Model & Benchmarks

* **Model File:** `runs/defect_opt_iter2/weights/best.pt`
* **Real-World Benchmark (16 Uncropped 4K Photos):**
  * Overall F1-Score: **0.798 – 0.805**
  * Chip Recall: **87.8%** | Precision: **83.7% – 90.0%**
  * Scratch Recall: **76.5%** | Precision: **81.2%**
  * Crack Recall: **55.6%** | Precision: **55.6%**
  * Total False Positives: Only 17 across all 16 4K images.
