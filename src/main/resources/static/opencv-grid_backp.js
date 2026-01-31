/**
 * Improved Sudoku Segmentation
 * Fixes: Glare handling, broken lines, and ignoring small noise artifacts.
 */
function segmentSudokuGrid(imgElement, callback) {
  try {
    // 1. Read and preprocess image
    let src = cv.imread(imgElement);
    let dst = new cv.Mat();
    let gray = new cv.Mat();
    let thresholded = new cv.Mat();
    
    // Grayscale
    cv.cvtColor(src, gray, cv.COLOR_RGBA2GRAY, 0);
    
    // Gaussian Blur to reduce high-freq noise
    cv.GaussianBlur(gray, gray, new cv.Size(5, 5), 0);
    
    // Adaptive Threshold (Handles shadows/lighting gradients better)
    cv.adaptiveThreshold(gray, thresholded, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY_INV, 11, 2);

    // [NEW] Morphological Dilation
    // This thickens the white lines. If glare broke a line, this connects it back together.
    let kernel = cv.Mat.ones(3, 3, cv.CV_8U);
    cv.dilate(thresholded, thresholded, kernel); 
    kernel.delete();

    // 2. Find contours
    let contours = new cv.MatVector();
    let hierarchy = new cv.Mat();
    // RETR_EXTERNAL retrieves only the extreme outer contours
    cv.findContours(thresholded, contours, hierarchy, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE);

    let maxArea = 0;
    let bestApprox = null;
    let approx = new cv.Mat();
    
    // [NEW] Minimum area requirement (15% of total image)
    // This prevents the code from picking up small shadows or noise blocks.
    let minRequiredArea = (src.cols * src.rows) * 0.15; 

    for (let i = 0; i < contours.size(); ++i) {
      let cnt = contours.get(i);
      let area = cv.contourArea(cnt);

      // Only consider contours that are big enough
      if (area > minRequiredArea) {
        let peri = cv.arcLength(cnt, true);
        // Approximation accuracy (0.02 is standard for squares)
        cv.approxPolyDP(cnt, approx, 0.02 * peri, true);
        
        // We look for a 4-sided polygon (Square/Rectangle)
        if (approx.rows === 4 && area > maxArea) {
          // Check convexity to ensure it's a proper shape, not a concave "pacman" shape
          if (cv.isContourConvex(approx)) {
             maxArea = area;
             if (bestApprox) bestApprox.delete();
             bestApprox = approx.clone();
          }
        }
      }
      cnt.delete();
    }

    // [Error Handling] If no large grid is found
    if (!bestApprox) {
      // Clean up memory
      src.delete(); dst.delete(); gray.delete(); thresholded.delete();
      contours.delete(); hierarchy.delete(); approx.delete();
      callback(null, "No Sudoku grid detected. Please move closer or reduce glare.");
      return;
    }

    // 3. Perspective Warp (unchanged logic)
    let cornerArray = [];
    for (let i = 0; i < 4; i++) {
      cornerArray.push({
        x: bestApprox.intPtr(i, 0)[0],
        y: bestApprox.intPtr(i, 0)[1]
      });
    }
    let sortedCorners = sortCorners(cornerArray);

    let size = 450; 
    let dsize = new cv.Size(size, size);
    let srcTri = cv.matFromArray(4, 1, cv.CV_32FC2, [
      sortedCorners[0].x, sortedCorners[0].y,
      sortedCorners[1].x, sortedCorners[1].y,
      sortedCorners[2].x, sortedCorners[2].y,
      sortedCorners[3].x, sortedCorners[3].y
    ]);
    let dstTri = cv.matFromArray(4, 1, cv.CV_32FC2, [
      0, 0, size, 0, size, size, 0, size
    ]);
    
    let M = cv.getPerspectiveTransform(srcTri, dstTri);
    cv.warpPerspective(src, dst, M, dsize);

    // 4. Slice Cells
    let cellCanvases = [];
    let cellSize = size / 9;
    for (let row = 0; row < 9; row++) {
      for (let col = 0; col < 9; col++) {
        let rect = new cv.Rect(col * cellSize, row * cellSize, cellSize, cellSize);
        let cellMat = dst.roi(rect);
        
        // Process for OCR (Clean borders)
        let cellProcessed = processCellForOCR(cellMat);
        
        let canvas = document.createElement('canvas');
        cv.imshow(canvas, cellProcessed);
        cellCanvases.push(canvas);
        
        cellMat.delete();
        cellProcessed.delete();
      }
    }

    // Final Cleanup
    src.delete(); dst.delete(); gray.delete(); thresholded.delete();
    contours.delete(); hierarchy.delete(); approx.delete();
    bestApprox.delete(); srcTri.delete(); dstTri.delete(); M.delete();

    callback(cellCanvases, null);

  } catch (err) {
    console.error(err);
    callback(null, "OpenCV Error: " + err);
  }
}

// (Keep your existing helper functions: sortCorners and processCellForOCR)
/**
 * COMPLETE SUDOKU SEGMENTATION LOGIC
 * Includes: segmentSudokuGrid, sortCorners, and processCellForOCR
 */

function segmentSudokuGrid(imgElement, callback) {
  try {
    // 1. Read and preprocess image
    let src = cv.imread(imgElement);
    let dst = new cv.Mat();
    let gray = new cv.Mat();
    let thresholded = new cv.Mat();
    
    // Grayscale
    cv.cvtColor(src, gray, cv.COLOR_RGBA2GRAY, 0);
    
    // Gaussian Blur to reduce high-freq noise
    cv.GaussianBlur(gray, gray, new cv.Size(5, 5), 0);
    
    // Adaptive Threshold (Handles shadows/lighting gradients better)
    cv.adaptiveThreshold(gray, thresholded, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY_INV, 11, 2);

    // Morphological Dilation: Thickens lines to fix broken grid segments caused by glare
    let kernel = cv.Mat.ones(3, 3, cv.CV_8U);
    cv.dilate(thresholded, thresholded, kernel); 
    kernel.delete();

    // 2. Find contours
    let contours = new cv.MatVector();
    let hierarchy = new cv.Mat();
    cv.findContours(thresholded, contours, hierarchy, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE);

    let maxArea = 0;
    let bestApprox = null;
    let approx = new cv.Mat();
    
    // Minimum area requirement (15% of total image) to ignore small noise
    let minRequiredArea = (src.cols * src.rows) * 0.15; 

    for (let i = 0; i < contours.size(); ++i) {
      let cnt = contours.get(i);
      let area = cv.contourArea(cnt);

      if (area > minRequiredArea) {
        let peri = cv.arcLength(cnt, true);
        cv.approxPolyDP(cnt, approx, 0.02 * peri, true);
        
        // Check for 4 corners (Square/Rectangle) and convexity
        if (approx.rows === 4 && area > maxArea) {
          if (cv.isContourConvex(approx)) {
             maxArea = area;
             if (bestApprox) bestApprox.delete();
             bestApprox = approx.clone();
          }
        }
      }
      cnt.delete();
    }

    if (!bestApprox) {
      src.delete(); dst.delete(); gray.delete(); thresholded.delete();
      contours.delete(); hierarchy.delete(); approx.delete();
      if(bestApprox) bestApprox.delete();
      callback(null, "No Sudoku grid detected. Please move closer or reduce glare.");
      return;
    }

    // 3. Perspective Warp
    let cornerArray = [];
    for (let i = 0; i < 4; i++) {
      cornerArray.push({
        x: bestApprox.intPtr(i, 0)[0],
        y: bestApprox.intPtr(i, 0)[1]
      });
    }
    let sortedCorners = sortCorners(cornerArray);

    let size = 450; 
    let dsize = new cv.Size(size, size);
    let srcTri = cv.matFromArray(4, 1, cv.CV_32FC2, [
      sortedCorners[0].x, sortedCorners[0].y,
      sortedCorners[1].x, sortedCorners[1].y,
      sortedCorners[2].x, sortedCorners[2].y,
      sortedCorners[3].x, sortedCorners[3].y
    ]);
    let dstTri = cv.matFromArray(4, 1, cv.CV_32FC2, [
      0, 0, size, 0, size, size, 0, size
    ]);
    
    let M = cv.getPerspectiveTransform(srcTri, dstTri);
    cv.warpPerspective(src, dst, M, dsize);

    // 4. Slice Cells
    let cellCanvases = [];
    let cellSize = size / 9;
    for (let row = 0; row < 9; row++) {
      for (let col = 0; col < 9; col++) {
        let rect = new cv.Rect(col * cellSize, row * cellSize, cellSize, cellSize);
        let cellMat = dst.roi(rect);
        
        // Process cell for OCR (clean borders)
        let cellProcessed = processCellForOCR(cellMat);
        
        let canvas = document.createElement('canvas');
        cv.imshow(canvas, cellProcessed);
        cellCanvases.push(canvas);
        
        cellMat.delete();
        cellProcessed.delete();
      }
    }

    // Final Cleanup
    src.delete(); dst.delete(); gray.delete(); thresholded.delete();
    contours.delete(); hierarchy.delete(); approx.delete();
    bestApprox.delete(); srcTri.delete(); dstTri.delete(); M.delete();

    callback(cellCanvases, null);

  } catch (err) {
    console.error(err);
    callback(null, "OpenCV Error: " + err);
  }
}

/**
 * HELPER: Sorts 4 points into [Top-Left, Top-Right, Bottom-Right, Bottom-Left]
 */
function sortCorners(pts) {
  // Sort by Y (Top vs Bottom)
  pts.sort((a, b) => a.y - b.y);
  
  let top = pts.slice(0, 2);
  let bottom = pts.slice(2, 4);

  // Sort Top by X (Left vs Right)
  top.sort((a, b) => a.x - b.x);
  
  // Sort Bottom by X (Left vs Right)
  bottom.sort((a, b) => a.x - b.x);

  return [top[0], top[1], bottom[1], bottom[0]];
}

/**
 * HELPER: Cleans up a cell for OCR (Binary threshold + White Border)
 */
function processCellForOCR(mat) {
  let gray = new cv.Mat();
  let result = new cv.Mat();
  
  if (mat.channels() === 3 || mat.channels() === 4) {
      cv.cvtColor(mat, gray, cv.COLOR_RGBA2GRAY);
  } else {
      mat.copyTo(gray);
  }

  // Threshold to make text distinct
  cv.threshold(gray, result, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU);
  
  // Add white border to cover any grid lines that remain
  let w = result.cols;
  let h = result.rows;
  let margin = 6; 
  let white = new cv.Scalar(255, 255, 255);
  
  cv.rectangle(result, new cv.Point(0, 0), new cv.Point(w, margin), white, -1); // Top
  cv.rectangle(result, new cv.Point(0, h-margin), new cv.Point(w, h), white, -1); // Bottom
  cv.rectangle(result, new cv.Point(0, 0), new cv.Point(margin, h), white, -1); // Left
  cv.rectangle(result, new cv.Point(w-margin, 0), new cv.Point(w, h), white, -1); // Right

  gray.delete();
  return result;
}