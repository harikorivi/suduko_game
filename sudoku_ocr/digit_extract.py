from __future__ import annotations
import cv2
import numpy as np
from typing import Optional, Tuple
from .config import Config


def _clear_border(img: np.ndarray, ratio: float) -> np.ndarray:
    h, w = img.shape[:2]
    b = int(round(ratio * min(h, w)))
    img[:b, :] = 0
    img[-b:, :] = 0
    img[:, :b] = 0
    img[:, -b:] = 0
    return img


def _extract_digit_roi_internal(cell_bgr: np.ndarray, cfg: Config) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    gray = cv2.cvtColor(cell_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.convertScaleAbs(gray, alpha=cfg.contrast_alpha, beta=0)
    # We want the white glyph as foreground (255). Use non-inverted adaptive threshold first.
    thr = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv2.THRESH_BINARY, cfg.digit_adapt_block, cfg.digit_adapt_C)

    thr = _clear_border(thr, cfg.clear_border_ratio)

    def _pick_largest(bin_img: np.ndarray) -> np.ndarray | None:
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(bin_img, connectivity=8)
        if num_labels <= 1:
            return None
        areas = stats[1:, cv2.CC_STAT_AREA]
        max_idx = 1 + int(np.argmax(areas))
        area = stats[max_idx, cv2.CC_STAT_AREA]
        h, w = bin_img.shape[:2]
        cell_area = float(h*w)
        # Area range: 2%..45% of cell (allow thinner glyphs but keep large-artifact cap)
        if not (0.02*cell_area <= area <= 0.45*cell_area):
            return None
        y = stats[max_idx, cv2.CC_STAT_TOP]
        x = stats[max_idx, cv2.CC_STAT_LEFT]
        hh = stats[max_idx, cv2.CC_STAT_HEIGHT]
        ww = stats[max_idx, cv2.CC_STAT_WIDTH]
        # Aspect and size sanity
        if ww < 0.12*w or hh < 0.22*h or ww > 0.9*w or hh > 0.9*h:
            return None
        # Centroid should be roughly central (reject corner/cross-line blobs)
        cx, cy = centroids[max_idx]
        if not (0.25*w <= cx <= 0.75*w and 0.25*h <= cy <= 0.75*h):
            return None
        return bin_img[y:y+hh, x:x+ww]

    digit = _pick_largest(thr)

    # Fallbacks: try Otsu and a light morphological open to suppress outlines
    if digit is None:
        _, thr_otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        thr_otsu = _clear_border(thr_otsu, cfg.clear_border_ratio)
        digit = _pick_largest(thr_otsu)

    if digit is None:
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (3,3))
        thr_open = cv2.morphologyEx(thr, cv2.MORPH_OPEN, k, iterations=1)
        digit = _pick_largest(thr_open)

    # White-spot HSV mask fallback: pick bright, low-saturated pixels (white digits)
    if digit is None:
        hsv = cv2.cvtColor(cell_bgr, cv2.COLOR_BGR2HSV)
        h,s,v = cv2.split(hsv)
        white_sat = cv2.inRange(s, 0, cfg.white_s_max)
        white_val = cv2.inRange(v, cfg.white_v_thresh, 255)
        mask_white = cv2.bitwise_and(white_sat, white_val)
        # Suppress green outline influence
        green_mask = cv2.inRange(hsv, (cfg.green_h_low, cfg.green_s_min, cfg.green_v_min), (cfg.green_h_high, 255, 255))
        mask = cv2.bitwise_and(mask_white, cv2.bitwise_not(green_mask))
        mask = _clear_border(mask, cfg.clear_border_ratio)
        digit = _pick_largest(mask)

    # Parameter sweep fallback: try a few adaptive blocks/C values deterministically
    if digit is None:
        for b in (11, 17, 19):
            for cc in (2, 4):
                t = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                          cv2.THRESH_BINARY, b, cc)
                t = _clear_border(t, cfg.clear_border_ratio)
                k = cv2.getStructuringElement(cv2.MORPH_RECT, (3,3))
                t = cv2.morphologyEx(t, cv2.MORPH_OPEN, k, iterations=1)
                cand = _pick_largest(t)
                if cand is not None:
                    digit = cand
                    break
            if digit is not None:
                break

    if digit is None:
        return None, None

    # Normalize to 64x64; also recentre the mass into the patch to help OCR
    roi = cv2.resize(digit, (56, 56), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((64,64), dtype=np.uint8)
    canvas[4:60, 4:60] = roi
    return canvas, digit

def extract_digit_roi(cell_bgr: np.ndarray, cfg: Config | None = None) -> Optional[np.ndarray]:
    cfg = cfg or Config()
    roi, _ = _extract_digit_roi_internal(cell_bgr, cfg)
    return roi


def extract_digit_roi_debug(cell_bgr: np.ndarray, cfg: Config | None = None) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    cfg = cfg or Config()
    return _extract_digit_roi_internal(cell_bgr, cfg)
