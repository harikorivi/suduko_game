from __future__ import annotations
import numpy as np
from typing import List


def slice_cells(warp_bgr: np.ndarray, cell_margin: int = 3) -> list[np.ndarray]:
    h, w = warp_bgr.shape[:2]
    cell_h = h // 9
    cell_w = w // 9
    cells = []
    for r in range(9):
        for c in range(9):
            y0 = r * cell_h
            x0 = c * cell_w
            y1 = y0 + cell_h
            x1 = x0 + cell_w
            # inner margin to avoid grid lines
            y0m = min(max(y0 + cell_margin, 0), h)
            x0m = min(max(x0 + cell_margin, 0), w)
            y1m = max(min(y1 - cell_margin, h), y0m)
            x1m = max(min(x1 - cell_margin, w), x0m)
            cells.append(warp_bgr[y0m:y1m, x0m:x1m].copy())
    return cells
