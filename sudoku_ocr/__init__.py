"""Sudoku OCR package: offline, deterministic transcription of Sudoku grids.

Public API:
- get_sudoku_grid(image_bgr) -> np.ndarray shape (9,9) dtype=int
"""
from __future__ import annotations
import logging
from typing import Tuple
import numpy as np

from .grid_detect import detect_grid
from .cell_slice import slice_cells
from .digit_extract import extract_digit_roi
from .ocr import ocr_digit

logger = logging.getLogger(__name__)


def get_sudoku_grid(image_bgr: np.ndarray) -> np.ndarray:
    """End-to-end OCR pipeline that returns a 9x9 grid of integers.

    Ambiguities or missing digits are returned as 0. The function does not
    attempt to solve or fix contradictions.
    """
    warp, _ = detect_grid(image_bgr)
    cells = slice_cells(warp)
    digits: list[int] = []
    for cell in cells:
        roi = extract_digit_roi(cell)
        if roi is None:
            digits.append(0)
            continue
        val = ocr_digit(roi)
        digits.append(val)
    grid = np.array(digits, dtype=int).reshape(9, 9)
    return grid
