"""
Tries camera indices 0-5, grabs one frame from each that opens
successfully, and saves it as an image — so you can look at the saved
files and see which index is your phone (via DroidCam/Iriun) vs your
laptop's built-in webcam, without needing a trained model at all.

Usage:
    python find_camera_index.py
"""
import time
from pathlib import Path

import cv2

OUT_DIR = Path(__file__).resolve().parent / "camera_index_test"
WARMUP_SECONDS = 4  # DroidCam shows a "connecting" spinner for a bit before real video starts


def main():
    OUT_DIR.mkdir(exist_ok=True)
    found = []
    for idx in range(6):
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)  # CAP_DSHOW = more reliable/faster open on Windows
        if not cap.isOpened():
            cap.release()
            continue

        # Virtual cameras (like DroidCam) show a placeholder/spinner for a
        # bit while connecting — keep reading for a few seconds and keep
        # the LAST frame, instead of trusting an early one.
        frame = None
        start = time.time()
        while time.time() - start < WARMUP_SECONDS:
            ret, f = cap.read()
            if ret and f is not None:
                frame = f
        cap.release()

        if frame is None:
            continue
        out_path = OUT_DIR / f"camera_index_{idx}.jpg"
        cv2.imwrite(str(out_path), frame)
        found.append(idx)
        print(f"Index {idx}: working, saved a snapshot to {out_path}")

    if not found:
        print(
            "No camera indices responded. Make sure DroidCam Client is still "
            "open and connected, and that no other app is holding the camera."
        )
    else:
        print(f"\nFound {len(found)} working camera index(es): {found}")
        print(f"Open the images in {OUT_DIR} and check which one shows your "
              "phone's view (and whether the DroidCam watermark shows up in it).")
        print("Use that index with infer.py, e.g.: python infer.py --weights <path to a best.pt> --source <index>")


if __name__ == "__main__":
    main()
