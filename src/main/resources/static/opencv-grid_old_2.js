/**
 * BRUTE FORCE SUDOKU SEGMENTATION
 * Strategy: Find largest blob -> Force-calculate corners using geometric extremes.
 * Works on: Blurry images, rounded corners, broken lines.
 */
function segmentSudokuGrid(imgElement, callback) {
  try {
    let src = cv.imread(imgElement);
    let dst = new cv.Mat();
    let gray = new cv.Mat();
    let blurred = new cv.Mat();
    let thresholded = new cv.Mat();

    // 1. Aggressive Preprocessing
    cv.cvtColor(src, gray, cv.COLOR_RGBA2GRAY, 0);
    
    // Blur heavily to kill the wood texture
    cv.GaussianBlur(gray, blurred, new cv.Size(9, 9), 0);
    
    // Adaptive Threshold with large block size (19) to ignore fine grain
    cv.adaptiveThreshold(blurred, thresholded, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY_INV, 19, 2);

    // [CRITICAL] Morphological Closing
    // Fills gaps. If glare cuts a line, this "smudges" it closed.
    let kernel = cv.Mat.ones(5, 5, cv.CV_8U);
    cv.morphologyEx(thresholded, thresholded, cv.MORPH_CLOSE, kernel);

    // 2. Find Largest Contour (The "Blob")
    let contours = new cv.MatVector();
    let hierarchy = new cv.Mat();
    cv.findContours(thresholded, contours, hierarchy, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE);

    let maxArea = 0;
    let maxContour = null;
    let minRequiredArea = (src.cols * src.rows) * 0.20; // Must be 20% of screen

    for (let i = 0; i < contours.size(); ++i) {
      let cnt = contours.get(i);
      let area = cv.contourArea(cnt);
      if (area > maxArea) {
        maxArea = area;
        maxContour = cnt; // Just keep the pointer, don't clone yet
      }
    }

    if (!maxContour || maxArea < minRequiredArea) {
      cleanup();
      callback(null, "No grid found. Is the Sudoku board filling the screen?");
      return;
    }

    // 3. Force-Find Corners (Geometric Extremes)
    // We don't care if it has 4 corners. We find the pixel that is "most Top-Left", etc.
    // TL = min(x + y), BR = max(x + y)
    // TR = min(x - y), BL = max(x - y) ... roughly. 
    // Actually, a safer standard way is Sum vs Diff logic.
    
    // Convert contour to array of points
    let points = [];
    // maxContour data is 32S (integer), stored as x,y,x,y...
    // We access it directly.
    const data = maxContour.data32S; 
    for(let i = 0; i < data.length; i += 2){
        points.push({ x: data[i], y: data[i+1] });
    }

    // Initialize extremes
    let tl = points[0], tr = points[0], br = points[0], bl = points[0];
    let minSum = tl.x + tl.y;
    let maxSum = tl.x + tl.y;
    let minDiff = tl.x - tl.y;
    let maxDiff = tl.x - tl.y;

    for (let i = 1; i < points.length; i++) {
        let p = points[i];
        let sum = p.x + p.y;
        let diff = p.x - p.y;

        // Top-Left (Smallest sum of X+Y)
        if (sum < minSum) { minSum = sum; tl = p; }
        // Bottom-Right (Largest sum of X+Y)
        if (sum > maxSum) { maxSum = sum; br = p; }
        // Top-Right (Largest difference X-Y) -> X is big, Y is small
        if (diff > maxDiff) { maxDiff = diff; tr = p; }
        // Bottom-Left (Smallest difference X-Y) -> X is small, Y is big
        if (diff < minDiff) { minDiff = diff; bl = p; }
    }
    
    // We now have our 4 corners regardless of how wavy the line is.
    let srcTri = cv.matFromArray(4, 1, cv.CV_32FC2, [
      tl.x, tl.y,
      tr.x, tr.y,
      br.x, br.y,
      bl.x, bl.y
    ]);

    // 4. Perspective Warp
    let size = 450; 
    let dsize = new cv.Size(size, size);
    let dstTri = cv.matFromArray(4, 1, cv.CV_32FC2, [
      0, 0, size, 0, size, size, 0, size
    ]);
    
    let M = cv.getPerspectiveTransform(srcTri, dstTri);
    cv.warpPerspective(src, dst, M, dsize);

    // 5. Slice & Clean
    let cellCanvases = [];
    let cellSize = size / 9;
    
    for (let row = 0; row < 9; row++) {
      for (let col = 0; col < 9; col++) {
        let gap = 5; // Aggressive crop to remove grid lines
        let rect = new cv.Rect(
             (col * cellSize) + gap, 
             (row * cellSize) + gap, 
             cellSize - (2*gap), 
             cellSize - (2*gap)
        );
        
        // Bounds check
        if (rect.x < 0) rect.x = 0;
        if (rect.y < 0) rect.y = 0;
        if (rect.x + rect.width > dst.cols) rect.width = dst.cols - rect.x;
        if (rect.y + rect.height > dst.rows) rect.height = dst.rows - rect.y;

        let cellMat = dst.roi(rect);
        let cellProcessed = processCellForOCR(cellMat);
        
        let canvas = document.createElement('canvas');
        cv.imshow(canvas, cellProcessed);
        cellCanvases.push(canvas);
        
        cellMat.delete();
        cellProcessed.delete();
      }
    }

    cleanup();
    srcTri.delete(); dstTri.delete(); M.delete();
    callback(cellCanvases, null);

    function cleanup() {
      src.delete(); dst.delete(); gray.delete(); 
      blurred.delete(); thresholded.delete(); kernel.delete();
      contours.delete(); hierarchy.delete(); 
      // Note: maxContour does not need delete() if retrieved via get(), 
      // but contours.delete() handles the vector.
    }

  } catch (err) {
    console.error(err);
    callback(null, "OpenCV Error: " + err);
  }
}

// /**
//  * CORRECTED OCR PRE-PROCESSOR
//  * Fixes: Detects White-on-Dark text and inverts it to Black-on-White.
//  */
// function processCellForOCR(mat) {
//   let gray = new cv.Mat();
//   let binary = new cv.Mat();
  
//   // 1. Convert to Grayscale
//   if (mat.channels() === 3 || mat.channels() === 4) {
//       cv.cvtColor(mat, gray, cv.COLOR_RGBA2GRAY);
//   } else {
//       mat.copyTo(gray);
//   }

//   // 2. Otsu Thresholding
//   // Result A (Red Tile): Black Background (0), White Text (255)
//   // Result B (Paper Tile): White Background (255), Black Text (0)
//   cv.threshold(gray, binary, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU);
  
//   // 3. Detect Background Color & Normalize
//   // We check the border pixels. If the borders are mostly Black, it means
//   // the background is Black. We must INVERT it to make it White.
//   let whitePixels = 0;
//   let totalPixels = 0;
  
//   let rows = binary.rows;
//   let cols = binary.cols;
  
//   // Sample Top/Bottom rows and Left/Right columns
//   for (let i = 0; i < cols; i++) {
//     // Top row + Bottom row
//     if (binary.ucharPtr(0, i)[0] === 255) whitePixels++;
//     if (binary.ucharPtr(rows - 1, i)[0] === 255) whitePixels++;
//     totalPixels += 2;
//   }
//   for (let i = 0; i < rows; i++) {
//     // Left col + Right col
//     if (binary.ucharPtr(i, 0)[0] === 255) whitePixels++;
//     if (binary.ucharPtr(i, cols - 1)[0] === 255) whitePixels++;
//     totalPixels += 2;
//   }
  
//   // If >50% of the border is Black, we assume the image is inverted.
//   if (whitePixels < totalPixels / 2) {
//       cv.bitwise_not(binary, binary);
//   }

//   // 4. Clean Margins (Optional but recommended)
//   // Paint a white border to erase any grid lines that might confuse OCR
//   let margin = 3; 
//   let white = new cv.Scalar(255, 255, 255);
//   cv.rectangle(binary, new cv.Point(0, 0), new cv.Point(cols, margin), white, -1);
//   cv.rectangle(binary, new cv.Point(0, rows-margin), new cv.Point(cols, rows), white, -1);
//   cv.rectangle(binary, new cv.Point(0, 0), new cv.Point(margin, rows), white, -1);
//   cv.rectangle(binary, new cv.Point(cols-margin, 0), new cv.Point(cols, rows), white, -1);
  
//   gray.delete();
//   return binary;
// }

// /**
//  * 1000% FIX: Smart Cell Pre-processing
//  * 1. Cleans borders aggressively.
//  * 2. Checks if the cell is "Empty" (Noise only) -> Wipes it White.
//  * 3. Ensures Text is Black on White Background.
//  */
// function processCellForOCR(mat) {
//   let gray = new cv.Mat();
//   let binary = new cv.Mat();
  
//   // 1. Convert to Grayscale
//   if (mat.channels() === 3 || mat.channels() === 4) {
//       cv.cvtColor(mat, gray, cv.COLOR_RGBA2GRAY);
//   } else {
//       mat.copyTo(gray);
//   }

//   // 2. Adaptive Threshold (Better for wood texture than simple Otsu)
//   // This helps separate the number from the background texture
//   cv.adaptiveThreshold(gray, binary, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY_INV, 15, 5);

//   // 3. Clean the Borders (Erase grid lines)
//   // We paint a thick black border around the edge to remove any grid lines
//   let w = binary.cols;
//   let h = binary.rows;
//   let margin = 5; 
//   let black = new cv.Scalar(0, 0, 0); // Erase with Black (since we are in inverted mode)
  
//   cv.rectangle(binary, new cv.Point(0, 0), new cv.Point(w, margin), black, -1);
//   cv.rectangle(binary, new cv.Point(0, h-margin), new cv.Point(w, h), black, -1);
//   cv.rectangle(binary, new cv.Point(0, 0), new cv.Point(margin, h), black, -1);
//   cv.rectangle(binary, new cv.Point(w-margin, 0), new cv.Point(w, h), black, -1);

//   // 4. "Is Empty?" Check using Contours
//   // We look for connected shapes. If they are all tiny "dots", the cell is empty.
//   let contours = new cv.MatVector();
//   let hierarchy = new cv.Mat();
//   cv.findContours(binary, contours, hierarchy, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE);
  
//   let hasDigit = false;
//   let maxArea = 0;
  
//   // Scan all shapes in the cell
//   for (let i = 0; i < contours.size(); ++i) {
//     let cnt = contours.get(i);
//     let area = cv.contourArea(cnt);
//     let rect = cv.boundingRect(cnt);
    
//     // Logic: A digit is usually:
//     // a) Large area (> 4% of cell)
//     // b) Centered (not touching edge)
//     // c) Reasonable height (> 30% of cell height)
//     let cellArea = w * h;
    
//     // Filter noise: Must be bigger than a speck of dust
//     if (area > cellArea * 0.04) {
//        // Filter borders: Shouldn't be a thin line spanning the whole width/height
//        if (rect.width < w * 0.9 && rect.height < h * 0.9) {
//           hasDigit = true;
//           if (area > maxArea) maxArea = area;
//        }
//     }
//     cnt.delete();
//   }
  
//   contours.delete(); hierarchy.delete();

//   // 5. Final Output Generation
//   let result = new cv.Mat();
  
//   if (hasDigit) {
//       // If we found a digit, we want BLACK text on WHITE background.
//       // Currently 'binary' is White Text on Black BG (THRESH_BINARY_INV).
//       // So we Invert it to get Black Text on White.
//       cv.bitwise_not(binary, result);
//   } else {
//       // If no digit found (just noise), return a pure WHITE square.
//       // This ensures Tesseract returns "" (empty string).
//       result = new cv.Mat(h, w, cv.CV_8UC1, new cv.Scalar(255));
//   }

//   gray.delete(); binary.delete();
//   return result;
// }

/**
 * FINAL TUNED PROCESSOR
 * Fixes: broken/thin text by "thickening" (dilating) the digits.
 */
function processCellForOCR(mat) {
  let gray = new cv.Mat();
  let binary = new cv.Mat();
  
  // 1. Grayscale
  if (mat.channels() === 3 || mat.channels() === 4) {
      cv.cvtColor(mat, gray, cv.COLOR_RGBA2GRAY);
  } else {
      mat.copyTo(gray);
  }

  // 2. Adaptive Threshold (Keeps details better than Otsu)
  cv.adaptiveThreshold(gray, binary, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY_INV, 15, 3);

  // 3. [NEW] Dilate (Thicken) the characters
  // This heals broken lines (like the gap in '8' or '6')
  let kernel = cv.Mat.ones(2, 2, cv.CV_8U); 
  cv.dilate(binary, binary, kernel);
  kernel.delete();

  // 4. Clean Borders (Erase grid lines)
  let w = binary.cols;
  let h = binary.rows;
  let margin = 4; 
  let black = new cv.Scalar(0, 0, 0); 
  
  // Erase edges with Black
  cv.rectangle(binary, new cv.Point(0, 0), new cv.Point(w, margin), black, -1);
  cv.rectangle(binary, new cv.Point(0, h-margin), new cv.Point(w, h), black, -1);
  cv.rectangle(binary, new cv.Point(0, 0), new cv.Point(margin, h), black, -1);
  cv.rectangle(binary, new cv.Point(w-margin, 0), new cv.Point(w, h), black, -1);

  // 5. "Is Empty?" Check
  let contours = new cv.MatVector();
  let hierarchy = new cv.Mat();
  cv.findContours(binary, contours, hierarchy, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE);
  
  let hasDigit = false;
  
  // Scan for any substantial shape
  for (let i = 0; i < contours.size(); ++i) {
    let cnt = contours.get(i);
    let area = cv.contourArea(cnt);
    // Logic: Must be > 3% of cell area to be a digit (ignores dust)
    if (area > (w * h) * 0.03) {
          hasDigit = true;
    }
    cnt.delete();
  }
  
  contours.delete(); hierarchy.delete();

  // 6. Final Inversion (Black Text on White BG)
  let result = new cv.Mat();
  
  if (hasDigit) {
      // Invert: White Text(Black BG) -> Black Text(White BG)
      cv.bitwise_not(binary, result);
  } else {
      // Return Pure White (Empty)
      result = new cv.Mat(h, w, cv.CV_8UC1, new cv.Scalar(255));
  }

  gray.delete(); binary.delete();
  return result;
}