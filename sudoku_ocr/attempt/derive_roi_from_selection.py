import cv2
import numpy as np
import sys
import os

SEL_PATH = "/Users/harikorivi/Documents/GitHub/Suduko/temp/Require_selection.jpg"


def _mask_for_colored_rect(bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    # Common overlay colors: green, cyan, blue, red
    masks = []
    # Green
    masks.append(cv2.inRange(hsv, (40, 60, 60), (85, 255, 255)))
    # Cyan/Teal
    masks.append(cv2.inRange(hsv, (80, 60, 60), (100, 255, 255)))
    # Blue
    masks.append(cv2.inRange(hsv, (100, 60, 60), (130, 255, 255)))
    # Red (two ranges)
    masks.append(cv2.inRange(hsv, (0, 80, 60), (10, 255, 255)))
    masks.append(cv2.inRange(hsv, (170, 80, 60), (179, 255, 255)))
    m = masks[0]
    for k in masks[1:]:
        m = cv2.bitwise_or(m, k)
    # Also include channel-difference heuristic as fallback
    diff = bgr.max(axis=2).astype(np.int16) - bgr.min(axis=2).astype(np.int16)
    colorful = (diff > 40).astype(np.uint8) * 255
    m = cv2.bitwise_or(m, colorful)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel, iterations=1)
    m = cv2.morphologyEx(m, cv2.MORPH_DILATE, kernel, iterations=1)
    return m


def find_selection_rectangle(bgr):
    mask = _mask_for_colored_rect(bgr)
    h, w = bgr.shape[:2]
    border_margin = int(0.01 * min(w, h))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        # choose largest contour area not hugging border
        contours = sorted(contours, key=cv2.contourArea, reverse=True)
        for c in contours:
            x, y, ww, hh = cv2.boundingRect(c)
            if x <= border_margin or y <= border_margin or x + ww >= w - border_margin or y + hh >= h - border_margin:
                continue
            peri = cv2.arcLength(c, True)
            approx = cv2.approxPolyDP(c, 0.02 * peri, True)
            if len(approx) == 4:
                return approx.reshape(-1, 2).astype(np.float32)
            # Fallback to minAreaRect if more points
            rect = cv2.minAreaRect(c)
            box = cv2.boxPoints(rect)
            return box.astype(np.float32)

    # Try Hough lines to find a big inner rectangle
    gray_full = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    edges_h = cv2.Canny(gray_full, 50, 150)
    lines = cv2.HoughLinesP(
        edges_h, 1, np.pi / 180, threshold=80,
        minLineLength=int(0.6 * min(w, h)), maxLineGap=int(0.02 * min(w, h))
    )
    def _is_h(l):
        x1, y1, x2, y2 = l
        return abs(y1 - y2) <= 0.2 * abs(x1 - x2)
    def _is_v(l):
        x1, y1, x2, y2 = l
        return abs(x1 - x2) <= 0.2 * abs(y1 - y2)
    def _intersect(l1, l2):
        x1,y1,x2,y2 = map(float, l1)
        x3,y3,x4,y4 = map(float, l2)
        A = np.array([[x2-x1, x3-x4],[y2-y1, y3-y4]], dtype=float)
        b = np.array([x3-x1, y3-y1], dtype=float)
        det = np.linalg.det(A)
        if abs(det) < 1e-6:
            return None
        t,u = np.linalg.solve(A, b)
        return np.array([x1 + t*(x2-x1), y1 + t*(y2-y1)], dtype=np.float32)
    if lines is not None:
        lines = lines[:,0,:]
        hlines = [l for l in lines if _is_h(l)]
        vlines = [l for l in lines if _is_v(l)]
        if len(hlines) >= 2 and len(vlines) >= 2:
            top = min(hlines, key=lambda l: min(l[1], l[3]))
            bottom = max(hlines, key=lambda l: max(l[1], l[3]))
            left = min(vlines, key=lambda l: min(l[0], l[2]))
            right = max(vlines, key=lambda l: max(l[0], l[2]))
            p_tl = _intersect(top, left)
            p_tr = _intersect(top, right)
            p_br = _intersect(bottom, right)
            p_bl = _intersect(bottom, left)
            if None not in (p_tl, p_tr, p_br, p_bl):
                return np.array([p_tl, p_tr, p_br, p_bl], dtype=np.float32)

    # As last resort, edges on grayscale
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    edges = cv2.dilate(edges, kernel, iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    for c in contours:
        x, y, ww, hh = cv2.boundingRect(c)
        if x <= border_margin or y <= border_margin or x + ww >= w - border_margin or y + hh >= h - border_margin:
            continue
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) == 4:
            return approx.reshape(-1, 2).astype(np.float32)
        rect = cv2.minAreaRect(c)
        box = cv2.boxPoints(rect)
        return box.astype(np.float32)
    return None


def get_selection_ratios(path: str):
    if not os.path.exists(path):
        return None
    bgr = cv2.imread(path)
    if bgr is None:
        return None
    h, w = bgr.shape[:2]
    pts = find_selection_rectangle(bgr)
    if pts is None:
        return None
    # Order points tl,tr,br,bl by sum/diff
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(diff)]
    bl = pts[np.argmax(diff)]
    ordered = np.array([tl, tr, br, bl], dtype=np.float32)
    ratios = ordered / np.array([[w, h]], dtype=np.float32)
    return ratios


def main(path):
    if not os.path.exists(path):
        print("ERROR: selection image not found")
        sys.exit(1)
    bgr = cv2.imread(path)
    if bgr is None:
        print("ERROR: failed to read selection image")
        sys.exit(2)
    h, w = bgr.shape[:2]
    pts = find_selection_rectangle(bgr)
    if pts is None:
        print("ERROR: could not detect selection rectangle")
        sys.exit(3)
    # Order points tl,tr,br,bl by sum/diff
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(diff)]
    bl = pts[np.argmax(diff)]
    ordered = np.array([tl, tr, br, bl], dtype=np.float32)

    # Convert to normalized ratios
    ratios = ordered / np.array([[w, h]], dtype=np.float32)

    print("image_size:", w, h)
    print("points_px:", ordered.tolist())
    print("points_norm:", ratios.tolist())


if __name__ == "__main__":
    p = sys.argv[1] if len(sys.argv) > 1 else SEL_PATH
    main(p)
