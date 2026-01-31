import numpy as np
import cv2
from sudoku_ocr.digit_extract import extract_digit_roi
from sudoku_ocr.config import Config


def _synthetic_cell(value: int) -> np.ndarray:
    # Create a colored tile background with a white digit
    img = np.full((50, 50, 3), (50, 80, 90), dtype=np.uint8)
    if value != 0:
        cv2.putText(img, str(value), (12, 38), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255,255,255), 2, cv2.LINE_AA)
    return img


def test_empty_cell_returns_none():
    cell = _synthetic_cell(0)
    roi = extract_digit_roi(cell, Config())
    assert roi is None


def test_digit_cell_returns_roi():
    cell = _synthetic_cell(7)
    roi = extract_digit_roi(cell, Config())
    assert roi is not None
    assert roi.shape == (64,64)
