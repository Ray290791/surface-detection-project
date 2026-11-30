# Running on a laptop without a GPU (Iriun phone camera)

1. Copy `best.pt` into `defect_detection_project/` (or pass its path: `LAPTOP_DEMO.bat "C:\path\best.pt"`).
2. Install Python 3.10+ and run `LAPTOP_DEMO.bat`, option **4** (installs CPU PyTorch and the requirements).
3. Start Iriun on the phone and the Iriun desktop app on the laptop (same Wi-Fi, or USB). Close Zoom/Camera apps.
4. Option **3** saves a test photo from each camera index; the one showing your phone view is the index to use.
5. Option **1** starts the live view.

## How live mode works (important for the demo)
* The live window is a **fast preview**: one resized pass (`--live-imgsz 640`), detection every 2nd frame. It is less accurate than the benchmark pipeline and may miss faint scratches/small chips.
* Hold the tile steady and press **SPACE**: that frame is analysed with the **high-accuracy tiled pipeline** (1024 px tiles, 250 px overlap, containment NMS, thresholds scratch 0.35 / chip 0.60 / crack 0.50) and shown in a second window and saved to `runs/detect/predict/`. On CPU this takes several seconds.
* The reported F1 = 0.822 was measured with the tiled pipeline on 4K still photos, not with the live preview.

## Speed on CPU
Not measured on a real laptop. Expect the live preview to be only a few frames per second (use `--live-imgsz 480` or `--skip 3` in the .bat to speed it up) and tiled analysis of a 4K photo to take tens of seconds.
