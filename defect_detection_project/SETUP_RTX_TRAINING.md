# RTX GPU Training Guide (Targeting ~95% Accuracy)

This folder is configured for training on a PC with an **NVIDIA RTX Graphics Card** (RTX 30/40/50-series) and ample system RAM.

---

## 1. Quick Start (1-Click Training)

### On Windows:
Double-click:
```
train_on_rtx_gpu.bat
```
*Or run from PowerShell/CMD:*
```powershell
python scripts/train.py
```

The script automatically detects:
- Your GPU model and VRAM (e.g. RTX 4070 / RTX 5070 Ti)
- Tensor Core FP16 Automatic Mixed Precision (AMP)
- System RAM for in-memory dataset caching

---

## 2. Setting Up on a Fresh PC (If not using pre-packaged venv)

If you copy this folder to another PC without a pre-configured Python environment:

1. Open PowerShell or Command Prompt in this folder.
2. Create and activate a virtual environment:
   ```powershell
   python -m venv venv
   .\venv\Scripts\activate
   ```
3. Install **CUDA-enabled PyTorch**:
   ```powershell
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
   ```
4. Install remaining requirements:
   ```powershell
   pip install -r requirements.txt
   ```
5. Verify GPU is active:
   ```powershell
   python -c "import torch; print('CUDA Available:', torch.cuda.is_available(), 'GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"
   ```

---

## 3. High-Accuracy Configurations Applied

| Optimization | Value | Why it drives accuracy toward ~95% |
| :--- | :---: | :--- |
| **High Resolution (`imgsz`)** | `1024` | Hairline scratches and small crack fissures (~2-5 px wide) are preserved with crisp contrast instead of being blurred away by 640px downsampling. |
| **Model Architecture** | `yolov8s.pt` / `yolov8m.pt` | Small (11.2M params) or Medium (25.9M params) provides representational capacity to distinguish subtle stains from natural tile glaze variation. Pre-cached offline in the folder. |
| **Training Duration** | `150 epochs` | Gives the deep network sufficient time to learn fine edge textures and corner fractures without rushing. |
| **Learning Rate Schedule** | Cosine (`cos_lr=True`) | Gradually reduces the learning rate from `0.001` down to `0.00001`, settling into the sharpest validation loss minimum. |
| **Late Mosaic Suppression** | `close_mosaic=15` | Disables 4-image collage augmentation during the final 15 epochs so the model converges on pristine, realistic tile boundaries. |
| **RAM Caching (`cache='ram'`)** | Active | Keeps all images in system RAM, completely eliminating disk I/O bottlenecks and keeping the RTX GPU at 100% compute saturation. |
| **Physically-Consistent Placement** | Enforced | All chips are strictly on tile corners and edges; all colors are LAB-harmonized. Zero confusing artifact noise for the loss function. |

---

## 4. Customizing Training Commands

```powershell
# Default recommended training (Medium model, 1024px, 150 epochs):
python scripts/train.py --model yolov8m.pt --epochs 150 --imgsz 1024

# Ultra-sharp 1280px resolution (for 16GB+ VRAM cards):
python scripts/train.py --model yolov8s.pt --epochs 150 --imgsz 1280 --batch 8

# Fast sanity check run:
python scripts/train.py --preset fast
```

---

## 5. Output Weights & Real-Life Inference

When training finishes:
- The best performing model checkpoint is saved to:
  `runs/defect_yolov8_high_accuracy/weights/best.pt`
- Validation curves and confusion matrices are saved to:
  `runs/defect_yolov8_high_accuracy/`

### To test the trained model live on your camera / phone stream:
```powershell
python scripts/infer.py --weights runs/defect_yolov8_high_accuracy/weights/best.pt --source 0
```
*(Replace `0` with your phone/webcam index, or a video stream URL).*
