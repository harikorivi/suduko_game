/**
 * ROBUST SUDOKU DETECTOR (Canny Edge Version)
 * Fixes: Ignores shadows/blobs, focuses on grid lines.
 */
function segmentSudokuGrid(imgElement, callback) {
  try {
    // 1. Load and Preprocess
    let src = cv.imread(imgElement);
    let dst = new cv.Mat();
    let gray = new cv.Mat();
    let blurred = new cv.Mat();
    let edges = new cv.Mat();
    
    // Convert to Grayscale
    cv.cvtColor(src, gray, cv.COLOR_RGBA2GRAY, 0);
    
    // Gaussian Blur (Reduces noise so we don't detect dust as lines)
    cv.GaussianBlur(gray, blurred, new cv.Size(5, 5), 0);
    
    // [NEW] Canny Edge Detection
    // Thresholds: 50 (min), 150 (max). 
    // This finds the "skeleton" of the image (sharp lines) and ignores soft shadows.
    cv.Canny(blurred, edges, 50, 150, 3, false);

    // [NEW] Dilation
    // If the grid lines are thin or broken by glare, this thickens them 
    // to ensure they form a closed square loop.
    let kernel = cv.Mat.ones(3, 3, cv.CV_8U);
    cv.dilate(edges, edges, kernel); 

    // 2. Find Contours on the EDGE map (not the threshold map)
    let contours = new cv.MatVector();
    let hierarchy = new cv.Mat();
    cv.findContours(edges, contours, hierarchy, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE);

    let maxArea = 0;
    let bestApprox = null;
    let approx = new cv.Mat();
    
    // Minimum area constraint (Grid must be at least 10% of image)
    let minArea = (src.cols * src.rows) * 0.10;

    for (let i = 0; i < contours.size(); ++i) {
      let cnt = contours.get(i);
      let area = cv.contourArea(cnt);

      if (area > minArea) {
        let peri = cv.arcLength(cnt, true);
        // ApproxPolyDP simplifies the jagged edge into a geometric shape
        cv.approxPolyDP(cnt, approx, 0.02 * peri, true);
        
        // We want a shape with exactly 4 corners (Square/Rect)
        if (approx.rows === 4 && area > maxArea) {
           // Ensure it is convex (no dents)
           if (cv.isContourConvex(approx)) {
             maxArea = area;
             if (bestApprox) bestApprox.delete();
             bestApprox = approx.clone();
           }
        }
      }
      cnt.delete();
    }

    // [Error Handling] If no square grid found
    if (!bestApprox) {
      cleanup();
      callback(null, "Grid lines not detected. Try checking lighting or moving closer.");
      return;
    }

    // 3. Perspective Transform (Warp)
    // Convert contour points to standard JS array
    let cornerArray = [];
    for (let i = 0; i < 4; i++) {
      cornerArray.push({
        x: bestApprox.intPtr(i, 0)[0],
        y: bestApprox.intPtr(i, 0)[1]
      });
    }
    
    // Sort corners to: Top-Left, Top-Right, Bottom-Right, Bottom-Left
    let sortedCorners = sortCorners(cornerArray);

    // Define standard square size for processing
    let size = 450; 
    let dsize = new cv.Size(size, size);
    
    // Source Points (from image)
    let srcTri = cv.matFromArray(4, 1, cv.CV_32FC2, [
      sortedCorners[0].x, sortedCorners[0].y, // TL
      sortedCorners[1].x, sortedCorners[1].y, // TR
      sortedCorners[2].x, sortedCorners[2].y, // BR
      sortedCorners[3].x, sortedCorners[3].y  // BL
    ]);
    
    // Dest Points (flat square)
    let dstTri = cv.matFromArray(4, 1, cv.CV_32FC2, [
      0, 0, 
      size, 0, 
      size, size, 
      0, size
    ]);
    
    let M = cv.getPerspectiveTransform(srcTri, dstTri);
    cv.warpPerspective(src, dst, M, dsize);

    // 4. Slice Grid into 81 Cells
    let cellCanvases = [];
    let cellSize = size / 9;
    
    for (let row = 0; row < 9; row++) {
      for (let col = 0; col < 9; col++) {
        let rect = new cv.Rect(col * cellSize, row * cellSize, cellSize, cellSize);
        let cellMat = dst.roi(rect);
        
        // Process cell for OCR (Thresholding + Border Cleaning)
        let cellProcessed = processCellForOCR(cellMat);
        
        let canvas = document.createElement('canvas');
        // Optional: Resize for standard Tesseract input if needed, but 50x50 is usually fine
        cv.imshow(canvas, cellProcessed);
        cellCanvases.push(canvas);
        
        cellMat.delete();
        cellProcessed.delete();
      }
    }

    // Final Cleanup
    cleanup();
    bestApprox.delete(); srcTri.delete(); dstTri.delete(); M.delete();

    callback(cellCanvases, null);

    // Helper to clear memory
    function cleanup() {
      src.delete(); dst.delete(); gray.delete(); 
      blurred.delete(); edges.delete(); kernel.delete();
      contours.delete(); hierarchy.delete(); approx.delete();
    }

  } catch (err) {
    console.error(err);
    callback(null, "OpenCV Error: " + err);
  }
}

/**
 * Helper: Robust Corner Sorting
 * Ensures [Top-Left, Top-Right, Bottom-Right, Bottom-Left] order
 */
function sortCorners(pts) {
  // 1. Sort by Y coordinate (Ascending) -> [Top1, Top2, Bottom1, Bottom2]
  pts.sort((a, b) => a.y - b.y);
  
  // Grab top 2 and bottom 2
  let top = pts.slice(0, 2);
  let bottom = pts.slice(2, 4);

  // 2. Sort Top pair by X (Left is TL, Right is TR)
  top.sort((a, b) => a.x - b.x);
  
  // 3. Sort Bottom pair by X (Left is BL, Right is BR)
  bottom.sort((a, b) => a.x - b.x);

  return [top[0], top[1], bottom[1], bottom[0]];
}

/**
 * Helper: Cell Pre-processing for OCR
 * Cleans grid lines from the edges of the cell
 */
function processCellForOCR(mat) {
  let gray = new cv.Mat();
  let binary = new cv.Mat();
  
  // Convert to gray if needed
  if (mat.channels() === 3 || mat.channels() === 4) {
      cv.cvtColor(mat, gray, cv.COLOR_RGBA2GRAY);
  } else {
      mat.copyTo(gray);
  }

  // High contrast threshold (Otsu's method)
  cv.threshold(gray, binary, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU);
  
  // Remove Borders (The white "paint" over the edges)
  // This deletes the black grid lines that might confuse Tesseract
  let w = binary.cols;
  let h = binary.rows;
  let margin = 5; // Pixels to clear from edge
  let white = new cv.Scalar(255, 255, 255);
  
  cv.rectangle(binary, new cv.Point(0, 0), new cv.Point(w, margin), white, -1); // Top
  cv.rectangle(binary, new cv.Point(0, h-margin), new cv.Point(w, h), white, -1); // Bottom
  cv.rectangle(binary, new cv.Point(0, 0), new cv.Point(margin, h), white, -1); // Left
  cv.rectangle(binary, new cv.Point(w-margin, 0), new cv.Point(w, h), white, -1); // Right

  gray.delete();
  return binary;
}