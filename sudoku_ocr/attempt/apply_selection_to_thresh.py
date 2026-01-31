import os
import sys
import cv2
import numpy as np

from sudoku_ocr.attempt.derive_roi_from_selection import get_selection_ratios

SEL_DEFAULT = "/Users/harikorivi/Documents/GitHub/Suduko/temp/Require_selection.jpg"
THRESH_DEFAULT = "/Users/harikorivi/Documents/GitHub/Suduko/temp/thresh.jpg"
OUT_DIR = "/Users/harikorivi/Documents/GitHub/Suduko/temp"


def order_points(pts: np.ndarray) -> np.ndarray:
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(diff)]
    bl = pts[np.argmax(diff)]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def main(sel_path: str, thresh_path: str):
    ratios = get_selection_ratios(sel_path)
    if ratios is None:
        print("ERROR: could not read/derive selection ratios from:", sel_path)
        sys.exit(1)

    img = cv2.imread(thresh_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print("ERROR: could not read thresh image:", thresh_path)
        sys.exit(2)

    h, w = img.shape[:2]
    pts = ratios * np.array([[w, h]], dtype=np.float32)
    pts = order_points(pts.astype(np.float32))

    os.makedirs(OUT_DIR, exist_ok=True)

    # Draw contour on thresh (convert to BGR for coloring)
    bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    cnt = pts.reshape(4, 1, 2).astype(np.int32)
    cv2.drawContours(bgr, [cnt], -1, (0, 255, 0), 2)
    overlay_path = os.path.join(OUT_DIR, "detected_sudoku_from_manual_on_thresh.jpg")
    cv2.imwrite(overlay_path, bgr)

    # Warp using selection to 450x450 for inspection
    S = 450
    dst = np.array([[0, 0], [S - 1, 0], [S - 1, S - 1], [0, S - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(pts, dst)
    warp = cv2.warpPerspective(img, M, (S, S))
    warp_path = os.path.join(OUT_DIR, "warp_from_manual_on_thresh.jpg")
    cv2.imwrite(warp_path, warp)

    print("thresh size:", w, h)
    print("selection ratios (tl,tr,br,bl):", ratios.tolist())
    print("Saved:")
    print(" -", overlay_path)
    print(" -", warp_path)


if __name__ == "__main__":
    sel = sys.argv[1] if len(sys.argv) > 1 else SEL_DEFAULT
    thr = sys.argv[2] if len(sys.argv) > 2 else THRESH_DEFAULT
    main(sel, thr)
