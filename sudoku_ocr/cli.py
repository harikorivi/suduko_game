from __future__ import annotations
import argparse
import logging
import sys
from pathlib import Path
import cv2
import numpy as np
import yaml

from .config import Config
from .io_utils import load_image_bgr, capture_frame
from . import get_sudoku_grid
from .validate import to_flat_json


EXIT_OK = 0
EXIT_GRID_NOT_FOUND = 2
EXIT_OCR_FAILURE = 3
EXIT_IO_ERROR = 4


def _build_cfg(args: argparse.Namespace) -> Config:
    cfg = Config()
    if args.config:
        with open(args.config, "r") as f:
            data = yaml.safe_load(f) or {}
        cfg = Config(**{**cfg.__dict__, **data})
    # CLI overrides
    if args.tesseract_cmd:
        cfg = Config(**{**cfg.__dict__, "tesseract_cmd": args.tesseract_cmd})
    return cfg


def main() -> int:
    parser = argparse.ArgumentParser(description="Sudoku OCR (offline, deterministic)")
    parser.add_argument("--image", type=str, help="Path to image file", required=False)
    parser.add_argument("--webcam", action="store_true", help="Capture single frame from webcam")
    parser.add_argument("--config", type=str, help="YAML config path", required=False)
    parser.add_argument("--debug", type=str, help="Directory to save debug overlay", required=False)
    parser.add_argument("--tesseract-cmd", type=str, help="Path to tesseract binary", required=False)
    parser.add_argument("--log-level", type=str, default="INFO")
    args = parser.parse_args()

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO), format="%(levelname)s %(name)s: %(message)s")

    try:
        cfg = _build_cfg(args)
        if args.webcam:
            image = capture_frame()
        elif args.image:
            image = load_image_bgr(args.image)
        else:
            raise SystemExit("--image or --webcam required")

        grid = get_sudoku_grid(image)
        json_str = to_flat_json(grid)
        print(json_str)

        if args.debug:
            # Save rectified image and per-cell ROIs for inspection
            outdir = Path(args.debug)
            outdir.mkdir(parents=True, exist_ok=True)
            # Simple debug: save the warped grid from internal call isn't returned here; recompute
            from .grid_detect import detect_grid
            from .cell_slice import slice_cells
            from .digit_extract import extract_digit_roi_debug
            from .ocr import ocr_digit
            warp, quad = detect_grid(image)
            cv2.imwrite(str(outdir/"warp.png"), warp)
            cells = slice_cells(warp)
            with open(outdir/"per_cell.csv", "w") as f:
                f.write("row,col,value\n")
                for i, c in enumerate(cells):
                    r, col = divmod(i, 9)
                    cv2.imwrite(str(outdir/f"cell-{r}-{col}.png"), c)
                    roi, bin_img = extract_digit_roi_debug(c)
                    if bin_img is not None:
                        cv2.imwrite(str(outdir/f"cell-{r}-{col}-bin.png"), bin_img)
                    val = 0
                    if roi is not None:
                        val = ocr_digit(roi)
                    f.write(f"{r},{col},{val}\n")
        return EXIT_OK
    except FileNotFoundError:
        return EXIT_IO_ERROR
    except ValueError as e:
        if str(e) == "grid-not-found":
            return EXIT_GRID_NOT_FOUND
        return EXIT_OCR_FAILURE
    except Exception:
        return EXIT_OCR_FAILURE


if __name__ == "__main__":
    sys.exit(main())
