from __future__ import annotations
import cv2
import numpy as np
from typing import List, Optional


def draw_grid_overlay(image_bgr: np.ndarray, quad: np.ndarray, cells: list[np.ndarray] | None = None, cell_size: int | None = None) -> np.ndarray:
    vis = image_bgr.copy()
    quad = quad.astype(int)
    for i in range(4):
        cv2.line(vis, tuple(quad[i%4]), tuple(quad[(i+1)%4]), (0,255,0), 2)
    return vis


def annotate_cells(warp_bgr: np.ndarray, values: list[int]) -> np.ndarray:
    vis = warp_bgr.copy()
    h, w = vis.shape[:2]
    ch, cw = h//9, w//9
    for r in range(9):
        for c in range(9):
            v = values[r*9+c]
            y0, x0 = r*ch, c*cw
            cv2.rectangle(vis, (x0, y0), (x0+cw-1, y0+ch-1), (0,0,255), 1)
            if v:
                cv2.putText(vis, str(v), (x0+cw//3, y0+2*ch//3), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2, cv2.LINE_AA)
    return vis
