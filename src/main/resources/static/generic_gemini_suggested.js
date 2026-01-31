/**
 * Main function to detect grid, warp perspective, and slice into 81 cells.
 * Matches your callback signature: (imageElement, callback)
 */
function segmentSudokuGrid(imgElement, callback) {
  try {
    // 1. Load image from the HTML element
    let src = cv.imread(imgElement);
    let dst = new cv.Mat();
    
    // 2. Preprocessing: Grayscale + Gaussian Blur + Adaptive Threshold
    // This helps ignore the hand/background and highlights grid lines
    let gray = new cv.Mat();
    cv.cvtColor(src, gray, cv.COLOR_RGBA2GRAY, 0);
    cv.GaussianBlur(gray, gray, new cv.Size(5, 5), 0);
    let thresholded = new cv.Mat();
    cv.adaptiveThreshold(gray, thresholded, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY_INV, 11, 2);

    // 3. Find Contours (Looking for the largest square-ish shape)
    let contours = new cv.MatVector();
    let hierarchy = new cv.Mat();
    cv.findContours(thresholded, contours, hierarchy, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE);

    let maxArea = 0;
    let maxContourIndex = -1;
    let approx = new cv.Mat();
    let bestApprox = null;

    for (let i = 0; i < contours.size(); ++i) {
      let cnt = contours.get(i);
      let area = cv.contourArea(cnt);
      
      // Filter small noise
      if (area > 1000) {
        let peri = cv.arcLength(cnt, true);
        cv.approxPolyDP(cnt, approx, 0.02 * peri, true);
        
        // We are looking for a polygon with 4 corners (a square/rectangle)
        // and it should be the largest one found.
        if (approx.rows === 4 && area > maxArea) {
          maxArea = area;
          maxContourIndex = i;
          if (bestApprox) bestApprox.delete(); // cleanup previous best
          bestApprox = approx.clone();
        }
      }
    }

    if (maxContourIndex === -1 || !bestApprox) {
      // Clean up and return error
      src.delete(); dst.delete(); gray.delete(); thresholded.delete();
      contours.delete(); hierarchy.delete(); approx.delete();
      if(bestApprox) bestApprox.delete();
      callback(null, "Could not find a Sudoku grid in the image.");
      return;
    }

    // 4. Perspective Transform (The "Crop" & "Warp")
    // This straightens the angled photo into a flat square.
    
    // Extract the 4 corner points
    let cornerArray = [];
    for (let i = 0; i < 4; i++) {
      cornerArray.push({
        x: bestApprox.intPtr(i, 0)[0],
        y: bestApprox.intPtr(i, 0)[1]
      });
    }
    
    // Sort corners: Top-Left, Top-Right, Bottom-Right, Bottom-Left
    let sortedCorners = sortCorners(cornerArray);

    // Define the size of the new flat image (e.g., 450x450 for easy division by 9)
    let size = 450; 
    let dsize = new cv.Size(size, size);

    // Create the transformation matrix
    let srcTri = cv.matFromArray(4, 1, cv.CV_32FC2, [
      sortedCorners[0].x, sortedCorners[0].y, // TL
      sortedCorners[1].x, sortedCorners[1].y, // TR
      sortedCorners[2].x, sortedCorners[2].y, // BR
      sortedCorners[3].x, sortedCorners[3].y  // BL
    ]);
    let dstTri = cv.matFromArray(4, 1, cv.CV_32FC2, [
      0, 0, 
      size, 0, 
      size, size, 
      0, size
    ]);

    let M = cv.getPerspectiveTransform(srcTri, dstTri);
    cv.warpPerspective(src, dst, M, dsize);

    // 5. Slice into 81 cells
    let cellCanvases = [];
    let cellSize = size / 9;

    for (let row = 0; row < 9; row++) {
      for (let col = 0; col < 9; col++) {
        // Crop the individual cell
        let rect = new cv.Rect(col * cellSize, row * cellSize, cellSize, cellSize);
        let cellMat = dst.roi(rect);
        
        // Process cell for OCR (Grayscale -> Threshold -> Remove Borders)
        let cellProcessed = processCellForOCR(cellMat);
        
        // Convert OpenCV Mat to HTML Canvas for Tesseract
        let canvas = document.createElement('canvas');
        cv.imshow(canvas, cellProcessed);
        cellCanvases.push(canvas);

        cellMat.delete();
        cellProcessed.delete();
      }
    }

    // 6. Cleanup Memory (Crucial in OpenCV.js)
    src.delete(); dst.delete(); gray.delete(); thresholded.delete();
    contours.delete(); hierarchy.delete(); approx.delete(); bestApprox.delete();
    srcTri.delete(); dstTri.delete(); M.delete();

    // Return result
    callback(cellCanvases, null);

  } catch (err) {
    console.error(err);
    callback(null, "OpenCV Error: " + err);
  }
}

/** * Helper: Sorts 4 points into [TL, TR, BR, BL] 
 */
function sortCorners(pts) {
  // Sort by Y to separate top 2 from bottom 2
  pts.sort((a, b) => a.y - b.y);
  
  let top = pts.slice(0, 2);
  let bottom = pts.slice(2, 4);

  // Sort top by X to get TL, TR
  top.sort((a, b) => a.x - b.x);
  
  // Sort bottom by X to get BL, BR (Note: standard logic expects BR then BL usually in OpenCV ordering, 
  // but let's stick to geometric logic: BL is left (smaller x), BR is right (larger x))
  bottom.sort((a, b) => a.x - b.x);

  // Return specific order for warpPerspective: TL, TR, BR, BL
  return [top[0], top[1], bottom[1], bottom[0]];
}

/**
 * Helper: Cleans up a specific cell to make it easier for Tesseract
 * 1. Convert to grayscale/binary
 * 2. Clear the borders (remove grid lines from the digits)
 */
function processCellForOCR(mat) {
  let gray = new cv.Mat();
  let result = new cv.Mat();
  
  // Convert to grayscale
  if (mat.channels() === 3 || mat.channels() === 4) {
      cv.cvtColor(mat, gray, cv.COLOR_RGBA2GRAY);
  } else {
      mat.copyTo(gray);
  }

  // Binary threshold (makes digit black, background white, or vice versa)
  // Tesseract prefers black text on white background usually.
  cv.threshold(gray, result, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU);
  
  // Optional: Clean margins (remove 5px from edges to delete grid lines)
  let w = result.cols;
  let h = result.rows;
  let margin = 6; 
  
  // Draw white rectangles over the borders to erase grid lines
  let white = new cv.Scalar(255, 255, 255);
  cv.rectangle(result, new cv.Point(0, 0), new cv.Point(w, margin), white, -1); // Top
  cv.rectangle(result, new cv.Point(0, h-margin), new cv.Point(w, h), white, -1); // Bottom
  cv.rectangle(result, new cv.Point(0, 0), new cv.Point(margin, h), white, -1); // Left
  cv.rectangle(result, new cv.Point(w-margin, 0), new cv.Point(w, h), white, -1); // Right

  gray.delete();
  return result;
}