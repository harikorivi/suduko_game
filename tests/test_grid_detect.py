import cv2
import numpy as np
from sudoku_ocr.grid_detect import detect_grid
from sudoku_ocr.config import Config


def _make_grid_image(size=300):
    img = np.full((size, size, 3), 240, dtype=np.uint8)
    # draw outer square
    cv2.rectangle(img, (5,5), (size-6, size-6), (0,0,0), 3)
    # draw a few internal lines
    for i in range(1,9):
        t = 2 if i%3 else 3
        x = int(i*size/9)
        y = int(i*size/9)
        cv2.line(img, (x,6), (x,size-6), (0,0,0), t)
        cv2.line(img, (6,y), (size-6,y), (0,0,0), t)
    return img


def test_detect_grid_rectifies():
    img = _make_grid_image(320)
    # rotate and perspective warp a bit
    M = cv2.getRotationMatrix2D((160,160), 15, 1.0)
    rot = cv2.warpAffine(img, M, (320,320))
    warp, quad = detect_grid(rot, Config())
    assert warp.shape[0] == warp.shape[1]
    assert warp.shape[0] == Config().target_size
