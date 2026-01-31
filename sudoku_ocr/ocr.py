from __future__ import annotations
import pytesseract
import numpy as np
import cv2
from .config import Config, to_tess_config


def _postprocess_text(text: str) -> int:
    t = text.strip()
    if len(t) != 1 or t not in "123456789":
        return 0
    try:
        return int(t)
    except Exception:
        return 0


def ocr_digit(roi: np.ndarray, cfg: Config | None = None) -> int:
    cfg = cfg or Config()
    if cfg.tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = cfg.tesseract_cmd
    # Ensure grayscale
    if len(roi.shape) == 3:
        roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    # Our extractor yields white digit on black; Tesseract often prefers dark text on white.
    # Binarize and invert to make black digit on white background deterministically.
    _, roi_bin = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    roi_bin = 255 - roi_bin
    # Slight dilation to reinforce thin strokes
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (2,2))
    roi_bin = cv2.dilate(roi_bin, k, iterations=1)
    config = to_tess_config(cfg)
    text = pytesseract.image_to_string(roi_bin, config=config)
    return _postprocess_text(text)
