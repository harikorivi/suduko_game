from __future__ import annotations
"""Configuration for deterministic OCR pipeline.
Values can be overridden via CLI flags or YAML.
"""
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class Config:
    # General
    target_size: int = 450  # warped square size
    cell_margin: int = 3    # px margin inside each cell when slicing

    # Preprocessing
    contrast_alpha: float = 1.5
    blur_ksize: int = 5

    # Grid detection
    adapt_block: int = 21
    adapt_C: int = 3
    approx_eps_ratio: float = 0.02  # of perimeter

    # Digit extraction
    digit_adapt_block: int = 15
    digit_adapt_C: int = 3
    clear_border_ratio: float = 0.1
    min_digit_area_ratio: float = 0.02
    # White mask heuristics (HSV). Used as a fallback for white digits on dark tiles
    white_v_thresh: int = 190
    white_s_max: int = 100

    # Green outline suppression (HSV)
    green_h_low: int = 40
    green_h_high: int = 85
    green_s_min: int = 80
    green_v_min: int = 60

    # OCR
    tesseract_cmd: Optional[str] = None  # e.g., "/usr/local/bin/tesseract"
    ocr_psm: int = 10
    ocr_oem: int = 3
    ocr_whitelist: str = "123456789"
    ocr_min_conf: int = 60


def to_tess_config(cfg: Config) -> str:
    return f"--oem {cfg.ocr_oem} --psm {cfg.ocr_psm} -c tessedit_char_whitelist={cfg.ocr_whitelist}"
