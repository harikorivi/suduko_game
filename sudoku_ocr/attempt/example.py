import cv2
import numpy as np
import pytesseract
from sudoku_ocr.attempt.derive_roi_from_selection import get_selection_ratios

# If on Windows, set your tesseract path like:
# pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

import os

def load_image_from_disk(path: str):
    """
    Load a Sudoku picture from your system using cv2.imread.
    Returns a BGR image as NumPy array. Raises if file is invalid. [web:31][web:32]
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Image not found: {path}")

    image = cv2.imread(path)  # BGR image [web:31]
    if image is None:
        raise RuntimeError(f"Failed to load image (unsupported format?): {path}")

    return image
# -----------------------------
# Step 0: Utility - order points
# -----------------------------
def order_points(pts: np.ndarray) -> np.ndarray:
    """
    Sort 4 points into [top-left, top-right, bottom-right, bottom-left].
    This is required for a correct perspective transform. [web:23]
    """
    rect = np.zeros((4, 2), dtype="float32")

    s = pts.sum(axis=1)              # x+y
    diff = np.diff(pts, axis=1)      # x-y

    rect[0] = pts[np.argmin(s)]      # top-left has smallest sum
    rect[2] = pts[np.argmax(s)]      # bottom-right has largest sum
    rect[1] = pts[np.argmin(diff)]   # top-right has smallest (x-y)
    rect[3] = pts[np.argmax(diff)]   # bottom-left has largest (x-y)
    return rect


# -----------------------------------------
# Step 1: Capture and basic preprocessing
# -----------------------------------------
def capture_frame_from_webcam(cam_index=0):
    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam")

    print("Press SPACE to capture. Press ESC to quit.")
    frame = None
    while True:
        ok, img = cap.read()
        if not ok:
            continue

        cv2.imshow("Webcam (SPACE=capture)", img)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC
            break
        if key == 32:  # SPACE
            frame = img.copy()
            break

    cap.release()
    cv2.destroyAllWindows()

    if frame is None:
        raise RuntimeError("No frame captured")
    return frame


def preprocess_for_grid(image_bgr: np.ndarray):
    """
    - Convert to gray
    - Gaussian blur
    - Adaptive threshold for strong black/white separation (good for uneven lighting)
    [web:6]
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (7, 7), 3)

    thresh = cv2.adaptiveThreshold(
        blur, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        11, 2
    )
    return gray, blur, thresh


# -----------------------------------------
# Step 2: Detect the Sudoku grid border
# -----------------------------------------

# Helper: find largest 4-point external quad from a binary image
# Returns 4x2 float32 points or None

def _largest_quad_from_thresh(thresh: np.ndarray) -> np.ndarray | None:
    cnts, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)
    for c in cnts[:10]:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return approx.reshape(-1, 2).astype(np.float32)
    return None


# Helper: reduce a 1D profile to up to k strongest peak centers, clustered by min_gap

def _find_line_centers(prof: np.ndarray, min_gap: int, thr_ratio: float, k: int = 10) -> list[int]:
    # simple smoothing
    if prof.ndim != 1:
        prof = prof.ravel()
    kernel = max(3, int(len(prof) * 0.005) | 1)  # odd kernel
    pad = kernel // 2
    if kernel > 3:
        box = np.ones(kernel, dtype=np.float32) / kernel
        prof_s = np.convolve(prof.astype(np.float32), box, mode='same')
    else:
        prof_s = prof.astype(np.float32)

    thr = prof_s.max() * thr_ratio
    idx = np.where(prof_s >= thr)[0]
    if idx.size == 0:
        return []

    # group contiguous indices with minimal gap
    groups = []
    start = idx[0]
    last = idx[0]
    for i in idx[1:]:
        if i - last > min_gap:
            groups.append((start, last))
            start = i
        last = i
    groups.append((start, last))

    # score groups by summed strength and keep top-k
    scored = []
    for a, b in groups:
        score = float(prof_s[a:b+1].sum())
        center = int((a + b) // 2)
        scored.append((score, center))
    scored.sort(reverse=True)  # strongest first
    centers = [c for _, c in scored[:k]]
    centers.sort()
    return centers


def find_sudoku_contour_(image_bgr: np.ndarray, thresh: np.ndarray):
    """
    - Canny edges (optional but helpful)
    - findContours on threshold image
    - choose largest 4-point contour as puzzle outline
    [web:6][web:29]
    """
    edges = cv2.Canny(thresh, 50, 150)

    # Find contours on threshold (common for Sudoku)
    contours, _ = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return None, edges

    # Sort by area desc, try to find a contour approximating 4 points
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    puzzle_cnt = None
    for c in contours[:10]:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) == 4:
            puzzle_cnt = approx
            break

    return puzzle_cnt, edges


def find_sudoku_contour(frame_bgr, thresh, use_manual: bool = False,
                         manual_sel_path: str = "/Users/harikorivi/Documents/GitHub/Suduko/temp/Require_selection.jpg"):
    """
    Return both:
      - puzzle_cnt: tight 4-point contour of the 9x9 Sudoku grid (no extra decorative borders)
      - edges: Canny edge image (for debugging)
    """
    # 0) Manual override: project user's selection ratios onto current thresh size
    if use_manual:
        ratios = get_selection_ratios(manual_sel_path)
        if ratios is not None:
            h, w = thresh.shape[:2]
            pts = (ratios * np.array([[w, h]], dtype=np.float32)).astype(np.float32)
            rect = order_points(pts)
            cnt = rect.reshape(4, 1, 2).astype(np.int32)
            edges = cv2.Canny(thresh, 60, 180)
            return cnt, edges

    # 1) Edges for debug
    edges = cv2.Canny(thresh, 60, 180)

    # 2) Try detecting the inner grid directly in original image space via line mask
    H, W = thresh.shape[:2]
    k0 = max(5, min(H, W) // 12)
    horiz_kernel0 = cv2.getStructuringElement(cv2.MORPH_RECT, (k0, 1))
    vert_kernel0 = cv2.getStructuringElement(cv2.MORPH_RECT, (1, k0))
    horiz0 = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, horiz_kernel0)
    vert0 = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, vert_kernel0)
    lines_mask0 = cv2.bitwise_or(horiz0, vert0)
    # Prefer erosion to avoid including outer decorative frames
    lines_mask0 = cv2.erode(lines_mask0, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), iterations=1)

    cnts0, _ = cv2.findContours(lines_mask0, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts0:
        c0 = max(cnts0, key=cv2.contourArea)
        hull0 = cv2.convexHull(c0)
        rect0 = cv2.minAreaRect(hull0)
        box0 = cv2.boxPoints(rect0).astype(np.float32)
        # Sanity: ensure area is not tiny and aspect not extreme
        area0 = float(cv2.contourArea(box0.reshape(-1,1,2)))
        aspect0 = rect0[1][0] / (rect0[1][1] + 1e-6) if rect0[1][1] > 0 else 1.0
        aspect0 = aspect0 if aspect0 >= 1.0 else 1.0 / aspect0
        if area0 >= 0.25 * (min(H, W) ** 2) and aspect0 <= 1.6:
            cnt0 = order_points(box0).reshape(4,1,2).astype(np.int32)
            if os.getenv("SUDOKU_DEBUG") == "1":
                out_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "temp"))
                dbg0 = cv2.cvtColor(lines_mask0, cv2.COLOR_GRAY2BGR)
                cv2.drawContours(dbg0, [cnt0], -1, (0,0,255), 2)
                cv2.imwrite(os.path.join(out_dir, "lines_mask_full.jpg"), lines_mask0)
                cv2.imwrite(os.path.join(out_dir, "lines_mask_full_overlay.jpg"), dbg0)
            return cnt0, edges
        else:
            ys0, xs0 = np.where(lines_mask0 > 0)
            if xs0.size > 0 and ys0.size > 0:
                left0, right0 = int(xs0.min()), int(xs0.max())
                top0, bottom0 = int(ys0.min()), int(ys0.max())
                shrink0 = max(1, int(0.02 * min(H, W)))
                left0 = max(0, left0 + shrink0)
                top0 = max(0, top0 + shrink0)
                right0 = min(W - 1, right0 - shrink0)
                bottom0 = min(H - 1, bottom0 - shrink0)
                box0b = np.array([[left0, top0], [right0, top0], [right0, bottom0], [left0, bottom0]], dtype=np.float32)
                cnt0b = order_points(box0b).reshape(4,1,2).astype(np.int32)
                if os.getenv("SUDOKU_DEBUG") == "1":
                    out_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "temp"))
                    dbg0b = cv2.cvtColor(lines_mask0, cv2.COLOR_GRAY2BGR)
                    cv2.drawContours(dbg0b, [cnt0b], -1, (255,0,0), 2)
                    cv2.imwrite(os.path.join(out_dir, "lines_mask_full_overlay_b.jpg"), dbg0b)
                return cnt0b, edges

    # 3) Find a coarse outer quad from the threshold image (fallback path)
    outer = _largest_quad_from_thresh(thresh)
    if outer is None:
        return None, edges

    # 3) Warp the binary to a square to detect inner grid lines reliably
    S = 800  # working size; increase further for very thin lines
    rect = order_points(outer.astype(np.float32))
    dst = np.array([[0, 0], [S - 1, 0], [S - 1, S - 1], [0, S - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(rect, dst)
    warp_bin = cv2.warpPerspective(thresh, M, (S, S))
    # Optional debug dumps
    if os.getenv("SUDOKU_DEBUG") == "1":
        out_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "temp"))
        os.makedirs(out_dir, exist_ok=True)
        cv2.imwrite(os.path.join(out_dir, "warp_bin.jpg"), warp_bin)

    # 4) Build line mask (horizontal + vertical), then take the outermost contour
    k = max(5, S // 18)  # approx half cell size
    horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, 1))
    vert_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, k))
    horiz = cv2.morphologyEx(warp_bin, cv2.MORPH_OPEN, horiz_kernel)
    vert = cv2.morphologyEx(warp_bin, cv2.MORPH_OPEN, vert_kernel)
    lines_mask = cv2.bitwise_or(horiz, vert)
    # Prefer erosion to keep to inner grid boundary
    lines_mask = cv2.erode(lines_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), iterations=1)
    if os.getenv("SUDOKU_DEBUG") == "1":
        out_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "temp"))
        cv2.imwrite(os.path.join(out_dir, "lines_mask.jpg"), lines_mask)

    inner_quad_warp = None
    contours, _ = cv2.findContours(lines_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        c = max(contours, key=cv2.contourArea)
        # Use convex hull for stability against polygonal shapes, then try to approximate 4 corners
        hull = cv2.convexHull(c)
        peri = cv2.arcLength(hull, True)
        approx = cv2.approxPolyDP(hull, 0.04 * peri, True)
        if len(approx) == 4:
            inner_quad_warp = approx.reshape(-1, 2).astype(np.float32)
        else:
            # Fallback to minAreaRect of hull
            rect_ma = cv2.minAreaRect(hull)
            box = cv2.boxPoints(rect_ma)
            inner_quad_warp = box.astype(np.float32)
        if os.getenv("SUDOKU_DEBUG") == "1":
            dbg = cv2.cvtColor(lines_mask, cv2.COLOR_GRAY2BGR)
            cv2.drawContours(dbg, [inner_quad_warp.reshape(-1,1,2).astype(np.int32)], -1, (0,0,255), 2)
            out_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "temp"))
            cv2.imwrite(os.path.join(out_dir, "lines_mask_overlay.jpg"), dbg)

    # If that failed (broken grid), fall back to Hough extremes
    if inner_quad_warp is None:
        edges_warp = cv2.Canny(warp_bin, 50, 150)
        min_len = int(0.85 * S)
        max_gap = int(0.02 * S)
        lines = cv2.HoughLinesP(edges_warp, 1, np.pi / 180, threshold=120, minLineLength=min_len, maxLineGap=max_gap)

        def _is_h(l):
            x1, y1, x2, y2 = l
            return abs(y1 - y2) <= abs(x1 - x2)
        def _is_v(l):
            x1, y1, x2, y2 = l
            return abs(x1 - x2) <= abs(y1 - y2)
        def _intersect(l1, l2):
            x1, y1, x2, y2 = map(float, l1)
            x3, y3, x4, y4 = map(float, l2)
            A = np.array([[x2 - x1, x3 - x4], [y2 - y1, y3 - y4]], dtype=float)
            b = np.array([x3 - x1, y3 - y1], dtype=float)
            det = np.linalg.det(A)
            if abs(det) < 1e-6:
                return None
            t, u = np.linalg.solve(A, b)
            return np.array([x1 + t * (x2 - x1), y1 + t * (y2 - y1)], dtype=np.float32)

        if lines is not None:
            lines = lines[:, 0, :]
            h_lines = [l for l in lines if _is_h(l)]
            v_lines = [l for l in lines if _is_v(l)]
            if len(h_lines) >= 2 and len(v_lines) >= 2:
                top = min(h_lines, key=lambda l: min(l[1], l[3]))
                bottom = max(h_lines, key=lambda l: max(l[1], l[3]))
                left = min(v_lines, key=lambda l: min(l[0], l[2]))
                right = max(v_lines, key=lambda l: max(l[0], l[2]))
                p_tl = _intersect(top, left)
                p_tr = _intersect(top, right)
                p_br = _intersect(bottom, right)
                p_bl = _intersect(bottom, left)
                if None not in (p_tl, p_tr, p_br, p_bl):
                    inner_quad_warp = np.array([p_tl, p_tr, p_br, p_bl], dtype=np.float32)

    # If still none, use projection-based extremes near borders
    if inner_quad_warp is None:
        row_prof = (horiz > 0).sum(axis=1).astype(np.float32)
        col_prof = (vert > 0).sum(axis=0).astype(np.float32)
        min_gap = max(8, S // 20)
        rows = _find_line_centers(row_prof, min_gap=min_gap, thr_ratio=0.35, k=24)
        cols = _find_line_centers(col_prof, min_gap=min_gap, thr_ratio=0.35, k=24)
        if len(rows) >= 10 and len(cols) >= 10:
            rows_sorted = sorted(rows)
            cols_sorted = sorted(cols)
            # Use second and second-last peaks to skip any outer decorative border and the thick outer grid line
            top_y = rows_sorted[1]
            bottom_y = rows_sorted[-2]
            left_x = cols_sorted[1]
            right_x = cols_sorted[-2]
            inner_quad_warp = np.array([[left_x, top_y], [right_x, top_y], [right_x, bottom_y], [left_x, bottom_y]], dtype=np.float32)
        elif len(rows) >= 2 and len(cols) >= 2:
            # Fallback: pick extremes biased toward image borders
            margin = int(0.16 * S)
            def pick_edge(extrema, limit_low, limit_high, prefer_low=True):
                if prefer_low:
                    cand = [v for v in extrema if v <= limit_low]
                    return min(cand) if cand else min(extrema)
                else:
                    cand = [v for v in extrema if v >= limit_high]
                    return max(cand) if cand else max(extrema)
            top_y = pick_edge(rows, margin, S - 1 - margin, prefer_low=True)
            bottom_y = pick_edge(rows, margin, S - 1 - margin, prefer_low=False)
            left_x = pick_edge(cols, margin, S - 1 - margin, prefer_low=True)
            right_x = pick_edge(cols, margin, S - 1 - margin, prefer_low=False)
            inner_quad_warp = np.array([[left_x, top_y], [right_x, top_y], [right_x, bottom_y], [left_x, bottom_y]], dtype=np.float32)
        else:
            inset = int(0.02 * S)
            inner_quad_warp = np.array([[inset, inset], [S - 1 - inset, inset], [S - 1 - inset, S - 1 - inset], [inset, S - 1 - inset]], dtype=np.float32)

    # Validate area; if too small (likely a single cell), fallback to nonzero extents
    def _quad_area(q: np.ndarray) -> float:
        return float(cv2.contourArea(q.reshape(-1, 1, 2)))
    area_ratio_ok = True
    try:
        area_ratio_ok = _quad_area(inner_quad_warp) >= 0.4 * (S * S)
    except Exception:
        area_ratio_ok = False
    if not area_ratio_ok:
        ys, xs = np.where(lines_mask > 0)
        if xs.size > 0 and ys.size > 0:
            left, right = int(xs.min()), int(xs.max())
            top, bottom = int(ys.min()), int(ys.max())
            shrink = int(0.02 * S)
            left = max(0, left + shrink)
            top = max(0, top + shrink)
            right = min(S - 1, right - shrink)
            bottom = min(S - 1, bottom - shrink)
            inner_quad_warp = np.array([[left, top], [right, top], [right, bottom], [left, bottom]], dtype=np.float32)

    # 5) Map inner quad back to original image coordinates
    Minv = cv2.getPerspectiveTransform(dst, rect)
    inner_quad_orig = cv2.perspectiveTransform(inner_quad_warp.reshape(1, 4, 2), Minv)[0]

    return inner_quad_orig.reshape(4, 1, 2).astype(np.int32), edges

# -----------------------------------------
# Step 3: Perspective transform (warp)
# -----------------------------------------
def warp_to_square(image_bgr: np.ndarray, gray: np.ndarray, puzzle_cnt: np.ndarray, out_size=450):
    """
    Use 4 points to compute perspective transform and warp the puzzle to a flat square.
    This is essentially the 'four point transform' pattern. [web:23][web:6]
    """
    pts = puzzle_cnt.reshape(4, 2).astype("float32")
    rect = order_points(pts)
    (tl, tr, br, bl) = rect

    dst = np.array([
        [0, 0],
        [out_size - 1, 0],
        [out_size - 1, out_size - 1],
        [0, out_size - 1]
    ], dtype="float32")

    M = cv2.getPerspectiveTransform(rect, dst)
    warped_color = cv2.warpPerspective(image_bgr, M, (out_size, out_size))
    warped_gray = cv2.warpPerspective(gray, M, (out_size, out_size))
    return warped_color, warped_gray, M


# -----------------------------------------
# Step 4: Split into 81 cells
# -----------------------------------------
def split_into_cells(warped_gray: np.ndarray):
    """
    Divide the warped image into a 9x9 grid (81 cells).
    Mapping is direct: cell at (row, col) -> board[row][col]. [web:6]
    """
    h, w = warped_gray.shape[:2]
    cell_h = h // 9
    cell_w = w // 9

    cells = []
    for row in range(9):
        row_cells = []
        for col in range(9):
            y1, y2 = row * cell_h, (row + 1) * cell_h
            x1, x2 = col * cell_w, (col + 1) * cell_w
            cell = warped_gray[y1:y2, x1:x2]
            row_cells.append(cell)
        cells.append(row_cells)

    return cells


# ------------------------------------------------
# Step 5: Clean each cell + detect digit presence
# ------------------------------------------------
def extract_digit_from_cell(cell_gray: np.ndarray):
    """
    Goal: isolate a digit blob from the cell while avoiding grid lines.
    Strategy:
    - crop a margin to remove thick borders
    - threshold
    - find largest connected component and keep it if large enough
    This mirrors common Sudoku OCR pipelines. [web:6]
    """
    h, w = cell_gray.shape[:2]

    # Remove border area (grid lines are near edges)
    margin = int(min(h, w) * 0.12)
    roi = cell_gray[margin:h - margin, margin:w - margin]

    # Threshold inside cell
    roi_blur = cv2.GaussianBlur(roi, (3, 3), 0)
    roi_th = cv2.adaptiveThreshold(
        roi_blur, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        11, 2
    )

    # Quick "is empty?" check by pixel density
    filled_ratio = cv2.countNonZero(roi_th) / float(roi_th.size)
    if filled_ratio < 0.02:
        return None  # empty cell

    # Keep largest contour (assumed to be the digit)
    contours, _ = cv2.findContours(roi_th.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    c = max(contours, key=cv2.contourArea)
    x, y, bw, bh = cv2.boundingRect(c)

    # If bounding box too small, treat as noise
    if bw * bh < 0.03 * roi_th.size:
        return None

    digit = roi_th[y:y + bh, x:x + bw]
    return digit


# -----------------------------------------
# Step 6: OCR the digit with Tesseract
# -----------------------------------------
def ocr_single_digit(digit_bin: np.ndarray) -> int:
    """
    Uses pytesseract with:
    - PSM 10: single character
    - whitelist 1..9
    This is a common config for single digit OCR. [web:16]
    """
    # Resize to help OCR
    digit_resized = cv2.resize(digit_bin, (32, 32), interpolation=cv2.INTER_AREA)

    # Make sure it is 0/255, uint8
    digit_resized = (digit_resized > 0).astype(np.uint8) * 255

    config = r"--oem 3 --psm 10 -c tessedit_char_whitelist=123456789"
    text = pytesseract.image_to_string(digit_resized, config=config).strip()

    if len(text) != 1 or text not in "123456789":
        return 0
    return int(text)


# -----------------------------------------
# Step 7: Build 9x9 board
# -----------------------------------------
def build_board_from_cells(cells):
    board = [[0 for _ in range(9)] for _ in range(9)]

    for r in range(9):
        for c in range(9):
            digit_bin = extract_digit_from_cell(cells[r][c])
            if digit_bin is None:
                board[r][c] = 0
            else:
                board[r][c] = ocr_single_digit(digit_bin)

    return board


def main(debug=True, image_path="test_image.png"):
    #frame = capture_frame_from_webcam(0)
    # 1) Load from disk instead of capturing
    frame = load_image_from_disk(image_path)

    gray, blur, thresh = preprocess_for_grid(frame)
    puzzle_cnt, edges = find_sudoku_contour(frame, thresh)

    if debug:
        cv2.imshow("Input image", frame)
        cv2.imwrite("temp/input_image.jpg", frame)
        cv2.imshow("Gray", gray)
        cv2.imwrite("temp/gray.jpg", gray)
        cv2.imshow("Thresh (binary)", thresh)
        cv2.imwrite("temp/thresh.jpg", thresh)
        cv2.imshow("Edges (Canny)", edges)
        cv2.imwrite("temp/edges.jpg", edges)
        cv2.waitKey(1)

    if puzzle_cnt is None:
        print("Could not find Sudoku border contour (4 sides). Try better lighting / angle.")
        return

    vis = frame.copy()
    cv2.drawContours(vis, [puzzle_cnt], -1, (0, 255, 0), 3)
    if debug:
        cv2.imshow("Detected Sudoku contour", vis)
        cv2.imwrite("temp/detected_sudoku.jpg", vis)
        cv2.waitKey(1)

    warped_color, warped_gray, M = warp_to_square(frame, gray, puzzle_cnt, out_size=400)
    if debug:
        cv2.imshow("Warped puzzle (gray)", warped_gray)
        cv2.imwrite("temp/warped_puzzle.jpg", warped_gray)
        cv2.waitKey(1)

    cells = split_into_cells(warped_gray)

    # (Optional) Visual sanity check: show one cell, e.g. row 0 col 0
    if debug:
        test_digit = extract_digit_from_cell(cells[0][0])
        cv2.imshow("Cell[0][0] raw", cells[0][0])
        if test_digit is not None:
            cv2.imshow("Cell[0][0] extracted digit", test_digit)
        cv2.waitKey(1)
        cv2.destroyAllWindows()

    board = build_board_from_cells(cells)

    print("Recognized board (0 = blank):")
    for row in board:
        print(row)


if __name__ == "__main__":
    #main(debug=True)
    main(debug=True, image_path="/Users/harikorivi/Documents/GitHub/Suduko/src/resources/test_image.png")
