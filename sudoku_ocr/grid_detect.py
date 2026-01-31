from __future__ import annotations
import cv2
import numpy as np
from typing import Tuple
from .config import Config


def _order_quad(pts: np.ndarray) -> np.ndarray:
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(diff)]
    bl = pts[np.argmax(diff)]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def _preprocess(image_bgr: np.ndarray, cfg: Config) -> np.ndarray:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.convertScaleAbs(gray, alpha=cfg.contrast_alpha, beta=0)
    blur = cv2.GaussianBlur(gray, (cfg.blur_ksize, cfg.blur_ksize), 0)
    thr = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                cv2.THRESH_BINARY_INV, cfg.adapt_block, cfg.adapt_C)
    return thr


def _largest_quad_contour(bin_img: np.ndarray, eps_ratio: float) -> np.ndarray | None:
    contours, _ = cv2.findContours(bin_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    max_area = 0
    best = None
    for cnt in contours:
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, eps_ratio * peri, True)
        if len(approx) == 4:
            area = cv2.contourArea(approx)
            if area > max_area:
                max_area = area
                best = approx
    if best is None:
        return None
    return best.reshape(-1, 2).astype(np.float32)


def _hough_quad(bin_img: np.ndarray, size: Tuple[int, int]) -> np.ndarray | None:
    # Fallback if outer contour is broken: use Hough lines intersections
    edges = cv2.Canny(bin_img, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=120, minLineLength=min(size)//3, maxLineGap=10)
    if lines is None:
        return None
    lines = lines[:, 0, :]
    # Separate by orientation
    horizontals = [l for l in lines if abs(l[1] - l[3]) < abs(l[0] - l[2])]
    verticals = [l for l in lines if abs(l[0] - l[2]) < abs(l[1] - l[3])]
    if len(horizontals) < 2 or len(verticals) < 2:
        return None
    # Take extreme lines
    top = min(horizontals, key=lambda l: min(l[1], l[3]))
    bottom = max(horizontals, key=lambda l: max(l[1], l[3]))
    left = min(verticals, key=lambda l: min(l[0], l[2]))
    right = max(verticals, key=lambda l: max(l[0], l[2]))

    def intersect(l1, l2):
        x1,y1,x2,y2 = l1
        x3,y3,x4,y4 = l2
        A = np.array([[x2-x1, x3-x4], [y2-y1, y3-y4]], dtype=float)
        b = np.array([x3-x1, y3-y1], dtype=float)
        det = np.linalg.det(A)
        if abs(det) < 1e-6:
            return None
        t,u = np.linalg.solve(A, b)
        return np.array([x1 + t*(x2-x1), y1 + t*(y2-y1)], dtype=np.float32)

    p_tl = intersect(top, left)
    p_tr = intersect(top, right)
    p_br = intersect(bottom, right)
    p_bl = intersect(bottom, left)
    if None in (p_tl, p_tr, p_br, p_bl):
        return None
    return np.array([p_tl, p_tr, p_br, p_bl], dtype=np.float32)


def detect_grid(image_bgr: np.ndarray, cfg: Config | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Detect outer Sudoku boundary and rectify via perspective transform.

    Returns (warp_bgr, quadrilateral_points in original image order tl,tr,br,bl)
    Raises a ValueError if grid cannot be found.
    """
    cfg = cfg or Config()
    bin_img = _preprocess(image_bgr, cfg)
    quad = _largest_quad_contour(bin_img, cfg.approx_eps_ratio)
    if quad is None:
        quad = _hough_quad(bin_img, (image_bgr.shape[1], image_bgr.shape[0]))
    if quad is None:
        raise ValueError("grid-not-found")

    quad = _order_quad(quad)
    size = cfg.target_size
    dst = np.array([[0,0],[size-1,0],[size-1,size-1],[0,size-1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(quad, dst)
    warp = cv2.warpPerspective(image_bgr, M, (size, size))
    return warp, quad
