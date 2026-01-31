import sys
import os
import cv2
import numpy as np

# Import from example implementation in the same folder
from sudoku_ocr.attempt.example import find_sudoku_contour, order_points


def main(path: str):
    if not os.path.exists(path):
        print(f"ERROR: file not found: {path}")
        sys.exit(1)

    # Load grayscale (thresh.jpg is already binary-like)
    img_gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img_gray is None:
        print(f"ERROR: could not load image: {path}")
        sys.exit(2)

    # Ensure binary
    if img_gray.dtype != np.uint8:
        img_gray = img_gray.astype(np.uint8)
    # If it is not already 0/255, binarize with a fixed threshold
    unique_vals = np.unique(img_gray)
    if unique_vals.size > 4:
        _, bin_img = cv2.threshold(img_gray, 128, 255, cv2.THRESH_BINARY)
    else:
        bin_img = img_gray

    # Create a BGR canvas for visualization (same size)
    bgr = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)

    # Run the robust finder (frame_bgr not used internally, but pass bgr for shape)
    puzzle_cnt, edges = find_sudoku_contour(bgr, bin_img)

    # Save outputs under the project root's temp directory
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    out_dir = os.path.join(repo_root, "temp")
    os.makedirs(out_dir, exist_ok=True)
    print(f"Debug: saving outputs to {out_dir}")

    # Save edges for debug
    if edges is not None:
        cv2.imwrite(os.path.join(out_dir, "edges_from_thresh.jpg"), edges)

    if puzzle_cnt is None:
        print("Could not detect inner Sudoku grid contour.")
        sys.exit(3)

    vis = bgr.copy()
    cv2.drawContours(vis, [puzzle_cnt], -1, (0, 255, 0), 2)
    cv2.imwrite(os.path.join(out_dir, "detected_sudoku_from_thresh.jpg"), vis)

    # Warp to square from the detected inner grid
    pts = puzzle_cnt.reshape(4, 2).astype(np.float32)
    rect = order_points(pts)
    S = 450
    dst = np.array([[0, 0], [S - 1, 0], [S - 1, S - 1], [0, S - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(rect, dst)
    warp = cv2.warpPerspective(bgr, M, (S, S))
    cv2.imwrite(os.path.join(out_dir, "warped_from_thresh.jpg"), warp)

    print("Saved:")
    print(" - temp/edges_from_thresh.jpg")
    print(" - temp/detected_sudoku_from_thresh.jpg")
    print(" - temp/warped_from_thresh.jpg")


if __name__ == "__main__":
    img_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
        "temp",
        "thresh.jpg",
    )
    main(img_path)
