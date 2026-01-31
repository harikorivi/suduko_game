from __future__ import annotations
import cv2
import numpy as np
from typing import Optional


def load_image_bgr(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return img


def capture_frame(device_index: int = 0) -> np.ndarray:
    cap = cv2.VideoCapture(device_index)
    if not cap.isOpened():
        raise RuntimeError("webcam-open-failed")
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise RuntimeError("webcam-read-failed")
    return frame
