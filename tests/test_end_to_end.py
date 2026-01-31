import numpy as np
import cv2
from sudoku_ocr import get_sudoku_grid


def test_end_to_end_runs():
    # Use a small synthetic grid with digits placed. This test checks pipeline stability, not accuracy.
    size = 450
    img = np.full((size, size, 3), 230, dtype=np.uint8)
    # Draw grid
    for i in range(10):
        t = 2 if i%3 else 3
        x = int(i*size/9)
        cv2.line(img, (x,0), (x,size-1), (0,0,0), t)
        cv2.line(img, (0,x), (size-1,x), (0,0,0), t)
    # Place a few digits
    cv2.putText(img, '7', (size//9*1+20, size//9*1+50), cv2.FONT_HERSHEY_SIMPLEX, 2, (255,255,255), 3, cv2.LINE_AA)

    grid = get_sudoku_grid(img)
    assert grid.shape == (9,9)
    assert grid.dtype.kind in ("i", "u")
    assert grid.size == 81
