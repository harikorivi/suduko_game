# Sudoku OCR (offline, deterministic)

This repository provides a Python package and CLI that transcribes a Sudoku board from a single photo into a strict 9×9 array of integers (0–9). It does not solve Sudoku; it only transcribes placed digits. All processing is local and offline using OpenCV, NumPy, and Tesseract.

- Robust to rotation/perspective skew and partial/cropped borders
- Digits are white on darker tiles; green outlines and UI are ignored
- Ambiguities are returned as 0
- Deterministic thresholds with YAML/CLI overrides
- Optional debug artifacts for inspection

## Quick start

1) Install system dependencies
- macOS: `brew install tesseract`
- Linux (Debian/Ubuntu): `sudo apt-get install tesseract-ocr`

2) Install Python dependencies
```
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

3) Run the CLI
```
python -m sudoku_ocr.cli --image path/to/your_image.jpg --debug ocr-debug
```
On success, it prints exactly one line to stdout:
```
{"grid":[81 integers]}
```
Exit codes: 0 success; 2 grid-not-found; 3 OCR failure; 4 I/O error.

If Tesseract is not on PATH, provide its full path:
```
python -m sudoku_ocr.cli --image sample.jpg --tesseract-cmd /usr/local/bin/tesseract
```

## Architecture and design

Package layout (sudoku_ocr/):
- __init__.py
  - get_sudoku_grid(image_bgr) -> np.ndarray shape (9,9) dtype=int
- config.py
  - Config dataclass with deterministic defaults; YAML/CLI overrides
  - to_tess_config: builds Tesseract config string
- io_utils.py
  - load_image_bgr(), capture_frame()
- grid_detect.py
  - detect_grid(image) -> (warp_bgr, quadrilateral_points)
  - Steps:
    1. Preprocess: gray → contrast boost → Gaussian blur
    2. Adaptive threshold (mean) + inversion
    3. Largest 4-point contour via approxPolyDP(2% perimeter)
    4. Fallback: Hough line intersections if contour broken
    5. Perspective rectify to square (target_size, default 450×450)
- cell_slice.py
  - slice_cells(warp_bgr) -> List[np.ndarray] length 81
  - 9×9 uniform slicing with 2–3 px inner margin to avoid grid lines
- digit_extract.py
  - extract_digit_roi(cell_bgr) -> Optional[64×64 binary ROI]
  - Steps:
    1. Gray → contrast boost
    2. Adaptive Gaussian threshold + invert (white glyph on black)
    3. Clear 8–10% border to remove edges/highlights
    4. Keep largest connected component; reject if area <2% of cell or aspect too thin
    5. Resize to 64×64 for OCR
- ocr.py
  - ocr_digit(roi) -> int in {1..9} else 0
  - Tesseract config: `--oem 3 --psm 10 -c tessedit_char_whitelist=123456789`
  - Post-process: if not exactly one char 1–9, return 0
- validate.py
  - validate_grid(grid) and to_flat_json(grid) -> '{"grid":[...81 ints...]}' with strict separators
- viz.py (optional)
  - draw_grid_overlay, annotate_cells helpers for debug overlays
- cli.py
  - argparse; prints only the strict JSON to stdout
  - `--image` or `--webcam` input; `--debug` folder writes `warp.png` and per-cell crops

### Algorithms and thresholds (concrete values)
- Preprocessing: alpha 1.5 (contrast), Gaussian blur ksize 5
- Grid detect:
  - Adaptive mean threshold blockSize 21, C=3
  - approxPolyDP eps = 0.02 * perimeter
  - HoughLinesP fallback: threshold 120, minLineLength ~ min(W,H)/3
- Perspective target size: 450×450 px
- Cell margin: 3 px
- Digit extraction:
  - Adaptive Gaussian blockSize 15, C=3
  - Clear border ratio 0.1 (10%)
  - min_digit_area_ratio 0.02 (2%)
  - ROI output size: 64×64
- OCR:
  - OEM 3, PSM 10, whitelist 1–9; ambiguity → 0

### Ambiguity and robustness policy
- Multiple components or too-small/too-thin component → 0
- Low coverage after border-clear or blur/glare that prevents isolation → 0
- Partially cropped cells due to corner loss → 0
- Only reads placed digits (large, centered); tiny pencil notes are rejected by area/aspect thresholds

### Security, privacy, and offline compliance
- No network calls or telemetry
- Uses only open-source libraries: opencv-python, numpy, pytesseract, imutils, pyyaml, pytest
- All inputs processed in-memory; optional debug artifacts are local files only

## Programmatic usage
```
import cv2
import numpy as np
from sudoku_ocr import get_sudoku_grid
from sudoku_ocr.validate import to_flat_json

img = cv2.imread('sample.jpg')
grid = get_sudoku_grid(img)
json_line = to_flat_json(grid)
print(json_line)  # {"grid":[...81 ints...]}
```

## Configuration
Create a YAML file to override defaults:
```
# config.yaml
target_size: 500
cell_margin: 3
contrast_alpha: 1.6
blur_ksize: 5
adapt_block: 21
adapt_C: 3
approx_eps_ratio: 0.02

# Digit extraction
digit_adapt_block: 15
digit_adapt_C: 3
clear_border_ratio: 0.1
min_digit_area_ratio: 0.02

# OCR
ocr_psm: 10
ocr_oem: 3
ocr_whitelist: "123456789"
ocr_min_conf: 60
```
Use it via CLI:
```
python -m sudoku_ocr.cli --image sample.jpg --config config.yaml
```

## Debugging
Pass `--debug out_dir` to save:
- warp.png: rectified grid used for slicing
- cell-<r>-<c>.png: each cropped cell with inner margins

You can visualize recognized digits with `viz.annotate_cells` in your own scripts.

## Tests
Run unit tests:
```
pytest -q
```
- tests/test_grid_detect.py: synthetic skewed grid → warp succeeds
- tests/test_digit_extract.py: synthetic digits on colored tiles → ROI extracted; empty → None
- tests/test_end_to_end.py: pipeline stability smoke test

## Troubleshooting
- ModuleNotFoundError: numpy
  - Ensure you activated the venv and installed requirements: `pip install -r requirements.txt`
- Grid not found (exit 2)
  - Provide a clearer photo, ensure most of the 9×9 grid is visible. Try increasing contrast_alpha slightly via config.
- OCR returns zeros for most cells
  - Inspect debug crops; if digits are too small or washed out, adjust digit_adapt_block/digit_adapt_C or min_digit_area_ratio conservatively.
- Tesseract not found
  - Install Tesseract and, if necessary, pass `--tesseract-cmd` with its full path.

## Acceptance criteria mapping
- Strict JSON print of 81 ints: handled by validate.to_flat_json and cli
- Robustness to rotation/skew/crops: grid_detect contour + Hough fallback + perspective warp
- 0 for ambiguous/cropped/uncertain: digit_extract and ocr post-processing enforce
- Offline first; deterministic; logs available via `--log-level` (INFO/DEBUG)

## Example
```
python -m sudoku_ocr.cli --image src/resources/test_image.png --debug ocr-debug-cells-python
# => {"grid":[...,81 ints,...]}
```

curl -s -X POST http://localhost:8081/fileshare/clear-all | jq

```
bash -lc 'IMG="/Users/harikorivi/Documents/GitHub/Suduko/uploads/1000730064.jpg"; echo "Calling OCR for: $IMG"; curl -sS --fail "http://localhost:8081/api/v1/sudoku/ocr?path=${IMG}&includeConf=true" | head -c 300; echo; sel_dir=$(ls -td ocr-debug-cells/selection-* 2>/dev/null | head -n 1 || true); if [ -n "$sel_dir" ]; then echo "Latest selection debug dir: $sel_dir"; ls -1 "$sel_dir" | sed "s/^/  /"; else echo "No selection-* debug directories found yet (the running service may not include the latest Java changes; try rebuilding/restarting)."; fi; echo; echo "Most recent grid overlay images:"; ls -t ocr-debug-cells/grid-overlay-*.png 2>/dev/null | head -n 5 || echo "(none yet)";'
```

```
mvn -U org.codehaus.mojo:exec-maven-plugin:3.5.0:java -DskipTests -Dexec.mainClass=com.example.sudoku.ocr.SudokuGridExtractor -Dexec.args="/Users/harikorivi/Documents/GitHub/Suduko/uploads/1000730064.jpg ocr-debug-cells/extracted-1000730064.png"
```