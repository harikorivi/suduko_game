# Feature Design: Sudoku Grid Extraction via Camera (Mobile/Desktop) or Uploaded Image

## Goal

Enable users to quickly populate the interactive Sudoku entry grid by:
- Scanning a printed Sudoku board with their **device camera** (live capture), or
- Uploading a photo/image file (screenshot, scan, photo of a newspaper/book/page)

The extracted numerical grid is then inserted into the UI for user confirmation and solving.

---

## High-Level Flow

1. **User Actions:**
   - Click "Scan Grid" (open camera, take/upload a picture)
   - Or, "Upload Image" (select file from device)
2. **Frontend Flow:**
   - Preview the image
   - Detect and extract the Sudoku grid (correct for skew, crop to square)
   - Segment the grid into 81 cell images
   - Run OCR on each segmented cell to recognize digits (ignore empty or poorly recognized cells, mark as zero)
   - Fill the grid input UI with the recognized values
   - User confirms/examined/edits and proceeds as usual with solve/analyze

---

## Technical Design

### HTML/JS UI Changes

- Add **"Scan/Upload Sudoku Grid"** button to the interface.
- Offer either:
  - `<input type="file" accept="image/*" capture="environment">` (triggers camera on mobile, file picker on desktop)
  - Or a more advanced solution using WebRTC (`navigator.mediaDevices.getUserMedia`) for live camera stream; provide "Capture" button.

- Show preview after capture/upload.

### Client-Side Extraction & OCR Libraries

#### Options (all in-browser, no upload required):

- **jsQR** — For grid detection. Finds the bounding quadrilateral of strong contrast grid.
- **OpenCV.js** — For robust image processing (adaptive threshold, blurring, contour detection, perspective correction, splitting into 81 regions).
- **Tesseract.js** — For OCR number recognition in each cell.

#### Steps:

1. **Image Acquisition**
    - Get user image (upload, or live camera capture)
    - Show preview to user

2. **Grid Detection & Cropping**
    - Either use simple contour detection (OpenCV.js) to find/warp largest square,
    - Or use jsQR (works best for high-contrast, clean edges)

3. **Perspective Transform**
    - Correct for skew, map grid to 9x9 perfectly square region

4. **Cell Segmentation**
    - Divide cropped grid into 81 cells (equal squares)

5. **Digit OCR**
    - For each cell, pass cropped image to Tesseract.js
    - Post-process: Only accept 0 or 1 digit per cell. Accept nothing or confusion as zero.

6. **UI Population**
    - Insert recognized digits into main grid input and show to user for review/correction

7. **User Proceeds**
    - User can correct OCR mistakes and submit for solving as usual

---

## Pseudocode

```javascript
// On Scan/Upload
let image = getImageFromUser();
let gridImage = detectAndCropGrid(image); // OpenCV.js
let cells = splitIntoCells(gridImage);    // OpenCV.js
let numbers = await Promise.all(cells.map(cell => ocrWithTesseract(cell)));
populateGrid(numbers);
```

---

## UX Wireframe

- "Scan/Upload Sudoku Grid" [ ] | [Choose file]
- [Image preview] [Retake]
- [Extract/Auto-crop]
- [Recognized grid populates numeric matrix, editable for fixup]
- [Regular Solve/Clear/Copy tools]

---

## Error/Robustness Handling

- User can retry capture, re-upload, or manually edit after recognition
- If OCR fails/confuses certain cells, renders those as zero for easy hand-fix
- Supports both well-lit mobile photos and uploaded screenshot files

---

## Extension Points

- Use external OCR API for higher accuracy if browser-side is not sufficient
- Add postprocessing to enhance hard-to-read photos: filters, adaptive thresholding
- Offer camera grid overlay for easier alignment during picture capture

---

## Algorithms Used

- **Image preprocessing**: OpenCV.js (threshold, blur, contour/square find, perspective transform)
- **Grid segmentation**: 9x9 split after warp
- **OCR**: Tesseract.js (recognizes only numbers)
- **Client-only (privacy-safe)** by default; can be enhanced with backend/machine learning solutions if needed

---

**Result:**  
- Fast, intuitive mobile (and desktop) workflow to go from picture-to-grid-to-solve, optimizing usability for real-world, physical Sudoku puzzles.
