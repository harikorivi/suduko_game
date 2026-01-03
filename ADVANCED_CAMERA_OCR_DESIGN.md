# Advanced Design: Robust Sudoku Grid Extraction and OCR (Production-Quality)

## Objective

Enable the UI to read 9x9 Sudoku puzzles from real-world photos taken with the mobile (or desktop) camera, or from uploaded images, **with high reliability**, by:

- Automatically finding and extracting the grid area, correcting for distortion/skew
- Segmenting into 81 individual cell images
- Running digit OCR per cell, regardless of color/background/angle
- Assembling the full puzzle for user correction/solving

---

## System Components & Technologies

- **OpenCV.js:** Image processing, grid detection, contour finding, perspective transform, preprocessing, cell segmentation.
- **Tesseract.js:** OCR, but only for 1-digit-per-segmented-cell (not whole-board at once).
- **HTML5 Camera/File APIs:** Image acquisition, preview.
- **Optional:** WebWorkers for performance. You can keep all computation in-browser (privacy, speed).

---

## Major Steps & Algorithms

### 1. Image Acquisition

- Present UI controls for camera capture or file upload.
- Render a preview (for alignment/retake), convert to canvas for easy manipulation.

### 2. Sudoku Grid Location & Perspective Correction

- Use OpenCV.js to:
  - Convert image to grayscale
  - Apply Gaussian blur, adaptive threshold
  - Find largest contour approximating a square (the grid)
  - Approximate to four corners using polygonal approximation (approxPolyDP)
  - Warp perspective so grid appears as a perfect square, regardless of angle ("bird's-eye view")

### 3. Cell Segmentation

- Divide perfect square into 9x9 cell images by splitting rows and columns into equal parts.
- (Optionally, expand/contract boundaries slightly to avoid grid lines when segmenting)

### 4. Cell Preprocessing

For each cell:
- Convert to grayscale again
- Threshold (binarize) for clear digit/blank contrast
- Remove grid lines (via masking or morphology), trim borders

### 5. Per-cell OCR

- Pass each cell image to Tesseract.js (with whitelist 1-9).
- If no digit, treat as blank.
- Optional: Postprocess — ignore more than one digit, rescan, check confidence score.

### 6. Puzzle Assembly and Correction

- Assemble recognized digits into a 2D array
- Insert into UI/preview
- Let user edit/correct any wrong reads before solving

### 7. User Feedback

- Display progress ("Detecting... Extracting grid... Reading digits...")
- Overlay grid on the detected area in the preview for alignment/troubleshooting
- Retake or re-upload options
- Fast retry for bad images

---

## Pseudocode (Excerpt)

```javascript
function processSudokuImage(imageData) {
  let cvImage = cv.imread(imageData);
  cv.cvtColor(cvImage, cvImage, cv.COLOR_RGBA2GRAY, 0);
  cv.GaussianBlur(cvImage, cvImage, new cv.Size(11, 11), 0);
  cv.adaptiveThreshold(cvImage, cvImage, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C,
                       cv.THRESH_BINARY, 11, 2);
  // Find contours, pick the largest four-point polygon
  // Warp to square with perspectiveTransform(...)
  // Crop out individual 81 cell regions
  // For each, do cell preprocessing and OCR with TesseractJS
  // Return 2D array for grid
}
```

---

## UX/Workflow (User)

1. Click **"Start Camera"** or **"Upload Sudoku Photo"**
2. Align grid using an overlay, take/crop photo (option for manual crop if auto fails)
3. Wait while image is analyzed and cells recognized (show spinner/progress)
4. Review detected grid, adjust any missed digits (overlay magnifier/help/hint if needed)
5. Click "Solve" as with normal entry

---

## Error Handling and Edge Cases

- **Detection fails?**: Prompt for manual cropping or retry
- **Bad/missing corners**: Provide drag handles or "did we outline the grid right?" overlay
- **Low confidence digit?**: UI hint, request user hand-fix

---

## Scalability and Performance

- Use WebWorkers for OCR and CV so UI stays responsive
- Process at reasonable image resolution (<1MB) for real-time response on modern mobiles

---

## Dependency Integration

- **OpenCV.js:** `<script src="https://docs.opencv.org/3.4.0/opencv.js"></script>`
- **Tesseract.js:** `<script src="https://cdn.jsdelivr.net/npm/tesseract.js@5.0.0/dist/tesseract.min.js"></script>`
- **Custom JS:** Create reusable utility chain: imageLoad → preprocess → findGrid → warp → segment → ocr → assemble

---

## Optional Enhancements

- **Image upload fallback**: for desktop/laptop
- **Progressive enhancement:** Start with coarse grid, let user refine grid corners if needed
- **ML-backed grid finder/validator:** For difficult real-world cases

---

## Documentation and Extensibility

- All code components should be written as JS modules or functions with clear API
- Thoroughly document the steps, expected input/output, and UI state transitions
- Isolate OCR/grid detection so backend/alternative models can be swapped in

---

## References

- OpenCV.js doc: [https://docs.opencv.org/3.4.0/d5/d10/tutorial_js_root.html](https://docs.opencv.org/3.4.0/d5/d10/tutorial_js_root.html)
- Tesseract.js doc: [https://github.com/naptha/tesseract.js/](https://github.com/naptha/tesseract.js/)
- Practical examples: opensource Sudoku scanner web apps/projects for grid/corner find and warp

---

**Summary:**  
This well-documented plan covers the transition from MVP OCR to production-grade scanned Sudoku board detection and grid digit extraction, using in-browser JavaScript, proven computer vision, and OCR libraries.
