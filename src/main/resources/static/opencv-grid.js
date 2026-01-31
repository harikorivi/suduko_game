/**
 * 100% ROBUST SUDOKU SOLVER (Reconstruction Method)
 * Strategy: instead of cleaning the image, we extract the digit and 
 * draw it onto a fresh canvas. This kills 100% of background noise.
 */
function segmentSudokuGrid(imgElement, callback) {
  try {
    let src = cv.imread(imgElement);
    let gray = new cv.Mat();
    let blurred = new cv.Mat();
    let thresholded = new cv.Mat();
    let dst = new cv.Mat();

    // 1. Heavy Preprocessing to find the Grid
    cv.cvtColor(src, gray, cv.COLOR_RGBA2GRAY, 0);
    cv.GaussianBlur(gray, blurred, new cv.Size(11, 11), 0);
    cv.adaptiveThreshold(blurred, thresholded, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY_INV, 11, 10);

    // Close gaps in the grid lines
    let kernel = cv.Mat.ones(7, 7, cv.CV_8U);
    cv.morphologyEx(thresholded, thresholded, cv.MORPH_CLOSE, kernel);

    // Avoid over-connecting digits: use a light median blur instead of dilation
    cv.medianBlur(thresholded, thresholded, 3);

    // 2. Find Largest Square (The Grid)
    let contours = new cv.MatVector();
    let hierarchy = new cv.Mat();
    cv.findContours(thresholded, contours, hierarchy, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE);
    console.log('Contours after threshold:', contours.size());
    if (contours.size() < 10) {
      let edges = new cv.Mat();
      cv.Canny(blurred, edges, 30, 100);
      cv.findContours(edges, contours, hierarchy, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE);
      console.log('Contours after Canny fallback:', contours.size());
      edges.delete();
    }

    let maxArea = 0;
    let maxContour = null;
    let minArea = (src.cols * src.rows) * 0.05;

    console.log('Image size:', src.cols, 'x', src.rows, 'minArea:', minArea);

    for (let i = 0; i < contours.size(); ++i) {
      let cnt = contours.get(i);
      let area = cv.contourArea(cnt);
      console.log('Contour', i, 'area:', area);
      if (area > maxArea) {
        maxArea = area;
        maxContour = cnt;
      }
    }

    console.log('Max contour area:', maxArea, 'vs min:', minArea);

    if (!maxContour || maxArea < minArea) {
      // Fallback: Try non-inverted threshold
      cv.threshold(blurred, thresholded, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU);
      cv.findContours(thresholded, contours, hierarchy, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE);
      maxArea = 0;
      for (let i = 0; i < contours.size(); ++i) {
        let cnt = contours.get(i);
        let area = cv.contourArea(cnt);
        if (area > maxArea) {
          maxArea = area;
          maxContour = cnt;
        }
      }
      console.log('Fallback Otsu max area:', maxArea);
      if (!maxContour || maxArea < minArea) {
        cleanup();
        callback(null, "Grid not found. Please ensure the board is visible and well-lit.");
        return;
      }
    }

    // 3. Geometric Corner Finding (robust): approx to quad -> hull -> extreme points
    let tl = null, tr = null, br = null, bl = null;
    try {
      // Perimeter and polygon approximation
      const peri = cv.arcLength(maxContour, true);
      let approx = new cv.Mat();
      cv.approxPolyDP(maxContour, approx, 0.02 * peri, true);
      let ptsMat = approx;

      // If not 4 points, try convex hull and approximate again
      if (approx.rows() !== 4) {
        let hull = new cv.Mat();
        cv.convexHull(maxContour, hull, true, false);
        if (hull.rows() >= 4) {
          let approx2 = new cv.Mat();
          const peri2 = cv.arcLength(hull, true);
          cv.approxPolyDP(hull, approx2, 0.02 * peri2, true);
          ptsMat = approx2.rows() >= 4 ? approx2 : hull;
        } else {
          ptsMat = hull;
        }
      }

      // Collect candidate points
      let candidates = [];
      if (ptsMat && ptsMat.data32S && ptsMat.data32S.length >= 8) {
        const arr = ptsMat.data32S;
        for (let i = 0; i < arr.length; i += 2) candidates.push({ x: arr[i], y: arr[i + 1] });
      }
      if (candidates.length < 4) {
        // fallback to all contour points
        const data = maxContour.data32S;
        candidates = [];
        for (let i = 0; i < data.length; i += 2) candidates.push({ x: data[i], y: data[i + 1] });
      }

      // Select TL, TR, BR, BL by sum/diff extremes
      let minSum = Number.POSITIVE_INFINITY, maxSum = Number.NEGATIVE_INFINITY;
      let minDiff = Number.POSITIVE_INFINITY, maxDiff = Number.NEGATIVE_INFINITY;
      for (const p of candidates) {
        const s = p.x + p.y;
        const d = p.x - p.y;
        if (s < minSum) { minSum = s; tl = p; }
        if (s > maxSum) { maxSum = s; br = p; }
        if (d < minDiff) { minDiff = d; bl = p; }
        if (d > maxDiff) { maxDiff = d; tr = p; }
      }
      approx.delete && approx.delete();
    } catch (e) {
      console.warn('Corner approx failed, using extreme points:', e);
    }

    if (!tl || !tr || !br || !bl) {
      cleanup();
      callback(null, "Grid not found (corner detection).");
      return;
    }

    // 4. Warp Perspective
    let size = 450; 
    let dsize = new cv.Size(size, size);
    let srcTri = cv.matFromArray(4, 1, cv.CV_32FC2, [tl.x, tl.y, tr.x, tr.y, br.x, br.y, bl.x, bl.y]);
    let dstTri = cv.matFromArray(4, 1, cv.CV_32FC2, [0, 0, size, 0, size, size, 0, size]);
    let M = cv.getPerspectiveTransform(srcTri, dstTri);
    cv.warpPerspective(src, dst, M, dsize);

    // 5. Slice and RECONSTRUCT Cells
    let cellCanvases = [];
    let cellSize = size / 9;

    for (let row = 0; row < 9; row++) {
      for (let col = 0; col < 9; col++) {
        let gap = Math.max(3, Math.floor(cellSize * 0.08));
        let rect = new cv.Rect(
          (col * cellSize) + gap, 
          (row * cellSize) + gap, 
          cellSize - (2*gap), 
          cellSize - (2*gap)
        );

        // Safety bounds
        if (rect.x < 0) rect.x = 0; if (rect.y < 0) rect.y = 0;
        if (rect.x + rect.width > dst.cols) rect.width = dst.cols - rect.x;
        if (rect.y + rect.height > dst.rows) rect.height = dst.rows - rect.y;

        // Debug pre-checks before any Mat op
        console.log(
          `[Seg] Cell [${row},${col}] rect=`, JSON.stringify(rect),
          'gap:', gap, 'cellSize:', cellSize, 'dst size:', dst.cols, dst.rows
        );

        // Wrap each cell's processing in try/catch for full reporting
        try {
          const rectOk =
            rect &&
            typeof rect.x === 'number' && typeof rect.y === 'number' &&
            typeof rect.width === 'number' && typeof rect.height === 'number' &&
            rect.x >= 0 && rect.y >= 0 &&
            rect.width > 0 && rect.height > 0 &&
            rect.x + rect.width <= dst.cols &&
            rect.y + rect.height <= dst.rows;
          if (!rectOk) {
            console.warn(`[Seg] Cell [${row},${col}] BLANK fallback due to bad rect`, JSON.stringify(rect));
            let blankCanvas = document.createElement('canvas');
            blankCanvas.width = blankCanvas.height = Math.max(1, Math.floor(cellSize - (2 * gap)));
            let ctx = blankCanvas.getContext("2d");
            ctx.fillStyle = "#FFFFFF";
            ctx.fillRect(0, 0, blankCanvas.width, blankCanvas.height);
            cellCanvases.push(blankCanvas);
            continue;
          }
          let cellMat = dst.roi(rect);
          // Hybrid per-cell extraction: pick variant with "digit-like" blob, not simply maximum ink
          let cellProcessed;
          try {
            // Helper to choose best blob by area/aspect/centrality in given binarized Mat
            function chooseBestDigitBlob(mat, minA=0.05, maxA=0.65, minAsp=0.28, maxAsp=2.8) {
              let contours = new cv.MatVector(), hierarchy = new cv.Mat();
              cv.findContours(mat, contours, hierarchy, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE);
              let bestScore = -1, bestRect = null, bestBlob = null;
              const cx = mat.cols/2, cy = mat.rows/2, matA = mat.rows * mat.cols;
              for (let i = 0; i < contours.size(); ++i) {
                const cnt = contours.get(i);
                const rect = cv.boundingRect(cnt);
                const area = cv.contourArea(cnt);
                const asp = rect.width/rect.height;
                if (area < minA*matA || area > maxA*matA) continue;
                if (asp < minAsp || asp > maxAsp) continue;
                const dx = rect.x+rect.width/2-cx, dy = rect.y+rect.height/2-cy, dist = Math.hypot(dx,dy);
                const score = area/(1+dist);
                if (score > bestScore) { bestScore = score; bestRect = rect; bestBlob = cnt; }
              }
              if (bestRect) {
                let roi = mat.roi(bestRect);
                let result = cv.Mat.ones(mat.rows, mat.cols, cv.CV_8UC1); result.setTo(new cv.Scalar(255));
                let scale = Math.min((mat.rows-6)/bestRect.height, (mat.cols-6)/bestRect.width);
                let newW = Math.round(bestRect.width*scale), newH = Math.round(bestRect.height*scale);
                let resized = new cv.Mat();
                cv.resize(roi, resized, new cv.Size(newW, newH));
                let x = Math.floor((mat.cols-newW)/2), y = Math.floor((mat.rows-newH)/2);
                let resultRoi = result.roi(new cv.Rect(x,y,newW,newH));
                resized.copyTo(resultRoi);
                roi.delete(); resized.delete(); resultRoi.delete();
                contours.delete(); hierarchy.delete();
                return result;
              }
              contours.delete(); hierarchy.delete();
              return null;
            }
            // Adaptive (local contrast)
            let adaptive = cellMat.clone();
            if (adaptive.channels() > 1) {
                let gray = new cv.Mat();
                cv.cvtColor(adaptive, gray, cv.COLOR_RGBA2GRAY);
                adaptive.delete(); adaptive = gray;
            }
            cv.adaptiveThreshold(adaptive, adaptive, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY, 15, 8);
            let adaptBlob = chooseBestDigitBlob(adaptive);

            // HSV (white digit)
            let hsv = new cv.Mat();
            if (cellMat.channels() === 1) {
              cv.cvtColor(cellMat, hsv, cv.COLOR_GRAY2RGB);
              cv.cvtColor(hsv, hsv, cv.COLOR_RGB2HSV);
            } else {
              cv.cvtColor(cellMat, hsv, cv.COLOR_RGBA2RGB);
              cv.cvtColor(hsv, hsv, cv.COLOR_RGB2HSV);
            }
            let lower = new cv.Mat(hsv.rows, hsv.cols, hsv.type(), [0, 0, 180, 0]);
            let upper = new cv.Mat(hsv.rows, hsv.cols, hsv.type(), [180, 32, 255, 0]);
            let hsvMask = new cv.Mat();
            cv.inRange(hsv, lower, upper, hsvMask);
            lower.delete(); upper.delete();
            let kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, new cv.Size(3, 3));
            cv.morphologyEx(hsvMask, hsvMask, cv.MORPH_CLOSE, kernel);
            kernel.delete(); hsv.delete();
            let hsvBlob = chooseBestDigitBlob(hsvMask);

            // Otsu (global & fallback)
            let otsu = cellMat.clone();
            if (otsu.channels() > 1) {
                let gray = new cv.Mat();
                cv.cvtColor(otsu, gray, cv.COLOR_RGBA2GRAY);
                otsu.delete(); otsu = gray;
            }
            cv.threshold(otsu, otsu, 0, 255, cv.THRESH_BINARY+cv.THRESH_OTSU);
            let otsuBlob = chooseBestDigitBlob(otsu);

            // Best variant logic: prefer adaptive, then hsv, then otsu, then blank
            if (adaptBlob) {
              cellProcessed = adaptBlob;
              if (hsvBlob) hsvBlob.delete();
              if (otsuBlob) otsuBlob.delete();
            } else if (hsvBlob) {
              cellProcessed = hsvBlob;
              if (otsuBlob) otsuBlob.delete();
            } else if (otsuBlob) {
              cellProcessed = otsuBlob;
            } else {
              // No digit found, pure white fallback
              cellProcessed = cv.Mat.ones(cellMat.rows, cellMat.cols, cv.CV_8UC1);
              cellProcessed.setTo(new cv.Scalar(255));
            }
            adaptive.delete(); hsvMask.delete(); otsu.delete();
          } catch (err) {
            cellProcessed = cellMat.clone();
          }

          let rgb = new cv.Mat();
          cv.cvtColor(cellProcessed, rgb, cv.COLOR_GRAY2RGB);

          let canvas = document.createElement('canvas');
          cv.imshow(canvas, rgb);
          rgb.delete();

          try {
            const inkPx = (cellProcessed.rows * cellProcessed.cols) - cv.countNonZero(cellProcessed);
            canvas.dataset.ink = String(inkPx);
          } catch (_) {}
          try {
            const ksmall = cv.getStructuringElement(cv.MORPH_RECT, new cv.Size(2, 2));
            const makeUrl = (mat) => {
              const tmp = document.createElement('canvas');
              cv.imshow(tmp, mat);
              const url = tmp.toDataURL('image/png');
              return url;
            };
            canvas.dataset.variantBase = makeUrl(cellProcessed);
            let slim = new cv.Mat();
            cv.erode(cellProcessed, slim, ksmall);
            canvas.dataset.variantSlim = makeUrl(slim);
            slim.delete();
            let thick = new cv.Mat();
            cv.dilate(cellProcessed, thick, ksmall);
            canvas.dataset.variantThick = makeUrl(thick);
            thick.delete();
            ksmall.delete();
          } catch (variantErr) {
            console.warn('Variant generation skipped:', variantErr);
          }
          cellCanvases.push(canvas);
          cellMat.delete();
          cellProcessed.delete();
        } catch (cellSegErr) {
          console.error(`[Seg] ERROR at cell [${row},${col}]:`, cellSegErr, 'rect:', rect, 'gap:', gap, 'cellSize:', cellSize, 'dst:', dst.cols, dst.rows);
          let blankCanvas = document.createElement('canvas');
          blankCanvas.width = blankCanvas.height = Math.max(1, Math.floor(cellSize - (2 * gap)));
          let ctx = blankCanvas.getContext("2d");
          ctx.fillStyle = "#FFFFFF";
          ctx.fillRect(0, 0, blankCanvas.width, blankCanvas.height);
          cellCanvases.push(blankCanvas);
        }
      }
    }

    cleanup();
    srcTri.delete(); dstTri.delete(); M.delete();
    callback(cellCanvases, null);

    function cleanup() {
      src.delete(); dst.delete(); gray.delete(); 
      blurred.delete(); thresholded.delete(); kernel.delete();
      contours.delete(); hierarchy.delete();
    }
  } catch (err) {
    callback(null, "OpenCV Error: " + err);
  }
}

/**
 * RECONSTRUCTION PROCESSOR
 * 1. Finds all blobs in the cell.
 * 2. Picks ONLY the biggest blob (the number).
 * 3. Draws it fresh on a white background.
 * 4. Discards everything else (noise/texture).
 */
/**
 * TUNED "HEALING" PROCESSOR
 * 1. Uses Large-Block Thresholding to ignore wood grain.
 * 2. Uses Morphological Closing to "heal" broken digits (connects the dots).
 * 3. Adds padding so Tesseract doesn't fail on edges.
 */
// function processCellForOCR(mat) {
//   let gray = new cv.Mat();
//   let binary = new cv.Mat();
//   let kernel = cv.Mat.ones(3, 3, cv.CV_8U); // 3x3 kernel for "healing"
  
//   try {
//     // 1. Convert to Grayscale
//     if (mat.channels() === 3 || mat.channels() === 4) {
//         cv.cvtColor(mat, gray, cv.COLOR_RGBA2GRAY);
//     } else {
//         mat.copyTo(gray);
//     }

//     // 2. Large-Block Adaptive Threshold
//     // Block Size 41 (very large) ignores fine wood grain but keeps the big numbers.
//     // Constant 5 keeps it strict.
//     cv.adaptiveThreshold(gray, binary, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY_INV, 41, 5);

//     // 3. Morphological Closing (The Fix for Broken Digits)
//     // This "closes" gaps. It connects the top of the '5' to the bottom, etc.
//     cv.morphologyEx(binary, binary, cv.MORPH_CLOSE, kernel);

//     // 4. Remove Borders (Black out the edges)
//     // We paint a black border to ensure no grid lines confuse Tesseract.
//     let w = binary.cols;
//     let h = binary.rows;
//     let margin = 4;
//     let black = new cv.Scalar(0, 0, 0);
    
//     cv.rectangle(binary, new cv.Point(0, 0), new cv.Point(w, margin), black, -1);
//     cv.rectangle(binary, new cv.Point(0, h-margin), new cv.Point(w, h), black, -1);
//     cv.rectangle(binary, new cv.Point(0, 0), new cv.Point(margin, h), black, -1);
//     cv.rectangle(binary, new cv.Point(w-margin, 0), new cv.Point(w, h), black, -1);

//     // 5. Intelligent Noise Removal (Speckle Filter)
//     // Instead of keeping only the "biggest" blob, we remove only the "tiny" blobs.
//     let contours = new cv.MatVector();
//     let hierarchy = new cv.Mat();
//     cv.findContours(binary, contours, hierarchy, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE);

//     let hasDigit = false;
//     for (let i = 0; i < contours.size(); ++i) {
//       let cnt = contours.get(i);
//       let area = cv.contourArea(cnt);
//       // If it's just a tiny speck (noise), delete it (draw black over it)
//       if (area < 60) { 
//         cv.drawContours(binary, contours, i, black, -1);
//       } else {
//         // If we have at least one decent blob, we assume there's a number here
//         hasDigit = true;
//       }
//     }
    
//     // 6. Final Output Generation
//     let result = new cv.Mat();
    
//     if (hasDigit) {
//         // Add Padding! Tesseract hates text touching the edge.
//         // We copy the content into a slightly larger image with a white border.
//         let pad = 5;
//         let padded = new cv.Mat(h + pad*2, w + pad*2, cv.CV_8UC1, new cv.Scalar(0)); // Black bg
        
//         // Copy binary image into the center of 'padded'
//         let roi = padded.roi(new cv.Rect(pad, pad, w, h));
//         binary.copyTo(roi);
//         roi.delete();
        
//         // Invert to Black Text on White Background (Standard OCR format)
//         cv.bitwise_not(padded, result);
//         padded.delete();
//     } else {
//         // Return Pure White (Empty Cell)
//         result = new cv.Mat(h, w, cv.CV_8UC1, new cv.Scalar(255));
//     }

//     // Cleanup
//     gray.delete(); binary.delete(); kernel.delete(); 
//     contours.delete(); hierarchy.delete();
    
//     return result;

//   } catch(e) {
//     console.error(e);
//     return mat; // Fallback
//   }
// }
/**
 * LUMINANCE FILTER PROCESSOR (User Suggested)
 * Strategy: Global Thresholding.
 * Logic: "Keep only pixels brightness > 160. Make everything else Black."
 * This eliminates wood grain and red tiles instantly.
 */
// function processCellForOCR(mat) {
//   // this apporach is so cool
//   let gray = new cv.Mat();
//   let binary = new cv.Mat();
//   let kernel = cv.Mat.ones(2, 2, cv.CV_8U); // Small kernel to heal cracks
  
//   try {
//     // 1. Convert to Grayscale
//     if (mat.channels() === 3 || mat.channels() === 4) {
//         cv.cvtColor(mat, gray, cv.COLOR_RGBA2GRAY);
//     } else {
//         mat.copyTo(gray);
//     }

//     // 2. GLOBAL THRESHOLDING (The Key Fix)
//     // Instead of "Adaptive", we use a fixed cutoff.
//     // 160 is a safe bet: Wood/Red is usually < 120 brightness. White text is > 200.
//     // Any pixel brighter than 160 becomes White (255). All others become Black (0).
//     cv.threshold(gray, binary, 160, 255, cv.THRESH_BINARY);

//     // 3. Morphological Closing (Healing)
//     // Connects broken parts of the digits (like the gap in '8' or '5')
//     cv.morphologyEx(binary, binary, cv.MORPH_CLOSE, kernel);
    
//     // 4. Remove Borders (Black out the edges)
//     // Ensures no grid lines remain at the edges
//     let w = binary.cols;
//     let h = binary.rows;
//     let margin = 4;
//     let black = new cv.Scalar(0, 0, 0);
    
//     cv.rectangle(binary, new cv.Point(0, 0), new cv.Point(w, margin), black, -1); // Top
//     cv.rectangle(binary, new cv.Point(0, h-margin), new cv.Point(w, h), black, -1); // Bottom
//     cv.rectangle(binary, new cv.Point(0, 0), new cv.Point(margin, h), black, -1); // Left
//     cv.rectangle(binary, new cv.Point(w-margin, 0), new cv.Point(w, h), black, -1); // Right

//     // 5. Intelligent Noise Removal
//     // Remove isolated white speckles that are too small to be digits
//     let contours = new cv.MatVector();
//     let hierarchy = new cv.Mat();
//     cv.findContours(binary, contours, hierarchy, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE);

//     let hasDigit = false;
//     for (let i = 0; i < contours.size(); ++i) {
//       let cnt = contours.get(i);
//       let area = cv.contourArea(cnt);
      
//       // If area is very small (dust/glare), delete it.
//       if (area < 50) { 
//         cv.drawContours(binary, contours, i, black, -1);
//       } else {
//         // If we have a decent sized blob, we keep it.
//         hasDigit = true;
//       }
//     }
    
//     // 6. Final Output Generation
//     let result = new cv.Mat();
    
//     if (hasDigit) {
//         // Add Padding! Tesseract needs breathing room around the digit.
//         let pad = 6;
//         let padded = new cv.Mat(h + pad*2, w + pad*2, cv.CV_8UC1, new cv.Scalar(0)); // Black bg
        
//         // Copy our digit into the center
//         let roi = padded.roi(new cv.Rect(pad, pad, w, h));
//         binary.copyTo(roi);
//         roi.delete();
        
//         // INVERT: Tesseract expects Black Text on White Background.
//         // Currently we have White Text on Black BG. So we flip it.
//         cv.bitwise_not(padded, result);
//         padded.delete();
//     } else {
//         // Return Pure White (Empty Cell)
//         result = new cv.Mat(h, w, cv.CV_8UC1, new cv.Scalar(255));
//     }

//     // Cleanup
//     gray.delete(); binary.delete(); kernel.delete(); 
//     contours.delete(); hierarchy.delete();
    
//     return result;

//   } catch(e) {
//     console.error(e);
//     return mat; 
//   }
// }
/**
 * FINAL "CENTER & CLEAN" PROCESSOR
 * 1. threshold to find white pixels.
 * 2. extract the digit's bounding box.
 * 3. paste the digit into the CENTER of a fresh white canvas.
 * 4. inverts colors to Black-on-White for Tesseract.
 */
// function processCellForOCR(mat) {
//   let gray = new cv.Mat();
//   let binary = new cv.Mat();
  
//   try {
//     // 1. Grayscale
//     if (mat.channels() === 3 || mat.channels() === 4) {
//         cv.cvtColor(mat, gray, cv.COLOR_RGBA2GRAY);
//     } else {
//         mat.copyTo(gray);
//     }

//     // 2. High Threshold (User's excellent suggestion)
//     // Filter out everything except bright white paint.
//     cv.threshold(gray, binary, 150, 255, cv.THRESH_BINARY);

//     // 3. Find the Digit Blob
//     let contours = new cv.MatVector();
//     let hierarchy = new cv.Mat();
//     cv.findContours(binary, contours, hierarchy, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE);

//     // Find the largest blob that looks like a digit
//     let maxArea = 0;
//     let bestRect = null;
//     let imgArea = binary.cols * binary.rows;

//     for (let i = 0; i < contours.size(); ++i) {
//       let cnt = contours.get(i);
//       let area = cv.contourArea(cnt);
//       let rect = cv.boundingRect(cnt);
      
//       // Filter Noise:
//       // 1. Must be at least 3% of the cell size (ignores dust)
//       // 2. Must NOT be the whole cell (ignores borders)
//       if (area > imgArea * 0.03 && area < imgArea * 0.90) {
//         // Aspect Ratio Check: Digits are usually taller than they are wide.
//         // A wide, flat blob is usually a glare reflection, not a number.
//         let aspect = rect.height / rect.width;
//         if (aspect > 0.5) { 
//            if (area > maxArea) {
//              maxArea = area;
//              bestRect = rect;
//            }
//         }
//       }
//     }

//     // 4. Reconstruct the Image
//     // Create a fresh WHITE canvas (Standard Tesseract background)
//     let result = new cv.Mat(28, 28, cv.CV_8UC1, new cv.Scalar(255)); 

//     if (bestRect) {
//       // We found a digit! 
//       // A. Crop the digit from the original binary image
//       let digitRoi = binary.roi(bestRect);
      
//       // B. Resize it to fit nicely in our 28x28 box (e.g., 20px tall)
//       // This ensures all numbers are the same size, which Tesseract loves.
//       let scaleFactor = 20 / digitRoi.rows;
//       let newW = Math.round(digitRoi.cols * scaleFactor);
//       let newH = 20;
//       let scaledDigit = new cv.Mat();
//       cv.resize(digitRoi, scaledDigit, new cv.Size(newW, newH));

//       // C. Paste it into the CENTER of the result canvas
//       let startX = Math.floor((28 - newW) / 2);
//       let startY = Math.floor((28 - newH) / 2);
      
//       // We need to invert the digit logic here. 
//       // 'scaledDigit' is White-on-Black. We want Black-on-White.
//       // So we Invert the scaled digit first.
//       cv.bitwise_not(scaledDigit, scaledDigit);
      
//       // Copy it over
//       // (Advanced OpenCV copy: we copy the pixels into the target ROI)
//       for (let r = 0; r < newH; r++) {
//         for (let c = 0; c < newW; c++) {
//             // If pixel is Dark (ink), copy it.
//             if (scaledDigit.ucharPtr(r, c)[0] < 128) {
//                result.ucharPtr(startY + r, startX + c)[0] = 0;
//             }
//         }
//       }
      
//       digitRoi.delete(); scaledDigit.delete();
//     } 
//     // If no digit found, 'result' stays Pure White.

//     // Cleanup
//     gray.delete(); binary.delete(); contours.delete(); hierarchy.delete();
    
//     return result;

//   } catch(e) {
//     console.error(e);
//     return mat; 
//   }
// }

/**
 * HIGH-RES ROBUST PROCESSOR
 * 1. Force-clears cell borders (prevents black squares).
 * 2. Uses 60x60 resolution (fixes Tesseract "empty cell" errors).
 * 3. Centers digits perfectly.
 */
/**
 * THE "CONTRAST & CENTER" SOLVER
 * 1. Checks Contrast: If cell is flat (wood texture), ignore it.
 * 2. Thresholds: Keeps only bright white text.
 * 3. Centers: Crops the digit and places it in a 60x60 clean box.
 */
// function processCellForOCR(mat) {
//   let gray = new cv.Mat();
//   let binary = new cv.Mat();
//   let mean = new cv.Mat();
//   let stddev = new cv.Mat();
  
//   try {
//     // 1. Grayscale
//     if (mat.channels() === 3 || mat.channels() === 4) {
//         cv.cvtColor(mat, gray, cv.COLOR_RGBA2GRAY);
//     } else {
//         mat.copyTo(gray);
//     }

//     // 2. CONTRAST CHECK (The "Silver Bullet")
//     // We measure how much the pixels vary.
//     // Wood texture has low variance (< 30).
//     // White Text on Red has massive variance (> 50).
//     cv.meanStdDev(gray, mean, stddev);
//     let contrast = stddev.doubleAt(0, 0);
    
//     // Cleanup stats mats immediately
//     mean.delete(); stddev.delete();

//     // If contrast is low, it's an empty wood cell. Return Pure White.
//     if (contrast < 30) { 
//         gray.delete(); binary.delete();
//         return new cv.Mat(60, 60, cv.CV_8UC1, new cv.Scalar(255));
//     }

//     // 3. Thresholding (Targeting White Text)
//     // We use a safe high threshold. Text is ~255. Wood is ~180.
//     cv.threshold(gray, binary, 200, 255, cv.THRESH_BINARY);

//     // 4. Force-Clean Borders (Remove 6px from edges)
//     // This kills any red box borders that might have been detected
//     let w = binary.cols;
//     let h = binary.rows;
//     let margin = 6; 
//     let black = new cv.Scalar(0, 0, 0);
    
//     cv.rectangle(binary, new cv.Point(0, 0), new cv.Point(w, margin), black, -1);
//     cv.rectangle(binary, new cv.Point(0, h-margin), new cv.Point(w, h), black, -1);
//     cv.rectangle(binary, new cv.Point(0, 0), new cv.Point(margin, h), black, -1);
//     cv.rectangle(binary, new cv.Point(w-margin, 0), new cv.Point(w, h), black, -1);

//     // 5. Find the Digit Blob
//     let contours = new cv.MatVector();
//     let hierarchy = new cv.Mat();
//     cv.findContours(binary, contours, hierarchy, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE);

//     let bestRect = null;
//     let maxArea = 0;
//     let centerX = w / 2;
//     let centerY = h / 2;

//     for (let i = 0; i < contours.size(); ++i) {
//       let cnt = contours.get(i);
//       let rect = cv.boundingRect(cnt);
//       let area = cv.contourArea(cnt);
      
//       // Filter:
//       // Must be decent size (>30 pixels)
//       // Must NOT be the whole box (<90%)
//       // Must not be a flat line (Aspect ratio)
//       let aspect = rect.width / rect.height;
//       if (area > 30 && area < (w*h)*0.9 && aspect > 0.2 && aspect < 2.0) {
        
//         // DISTANCE HEURISTIC:
//         // We prefer blobs closer to the CENTER of the cell.
//         // This avoids corner noise artifacts.
//         let blobCX = rect.x + (rect.width / 2);
//         let blobCY = rect.y + (rect.height / 2);
//         let dist = Math.sqrt(Math.pow(blobCX - centerX, 2) + Math.pow(blobCY - centerY, 2));
        
//         // Weighted score: Area / Distance (Big things in the center win)
//         // Add 1 to dist to avoid div by zero
//         let score = area / (dist + 1);
        
//         if (score > maxArea) {
//           maxArea = score;
//           bestRect = rect;
//         }
//       }
//     }

//     // 6. Reconstruct on 60x60 Canvas
//     let result = new cv.Mat(60, 60, cv.CV_8UC1, new cv.Scalar(255)); // White Canvas

//     if (bestRect) {
//       let digitRoi = binary.roi(bestRect);
      
//       // Resize to standard height (40px)
//       let targetH = 40;
//       let scale = targetH / digitRoi.rows;
//       let targetW = Math.round(digitRoi.cols * scale);
      
//       if (targetW > 50) targetW = 50; // Cap width
      
//       let scaled = new cv.Mat();
//       cv.resize(digitRoi, scaled, new cv.Size(targetW, targetH));

//       // Paste in Center
//       let startX = Math.floor((60 - targetW) / 2);
//       let startY = Math.floor((60 - targetH) / 2);
      
//       // Invert Copy (White Pixels -> Black Ink)
//       for (let r = 0; r < targetH; r++) {
//         for (let c = 0; c < targetW; c++) {
//           if (scaled.ucharPtr(r, c)[0] > 128) {
//             result.ucharPtr(startY + r, startX + c)[0] = 0;
//           }
//         }
//       }
//       digitRoi.delete(); scaled.delete();
//     }

//     // Cleanup
//     gray.delete(); binary.delete(); contours.delete(); hierarchy.delete();
    
//     return result;

//   } catch(e) {
//     console.error(e);
//     // Fallback: Return empty white square
//     return new cv.Mat(60, 60, cv.CV_8UC1, new cv.Scalar(255));
//   }
// }

/**
 * COLOR-TARGETED PROCESSOR
 * Strategy: Ignores everything that isn't Pure White.
 * This effectively erases red tiles and wood grain based on color data.
 */
// function processCellForOCR(mat) {
//   let binary = new cv.Mat();
//   let hsv = new cv.Mat();
  
//   try {
//     // 1. Convert to HSV color space (better for isolating specific colors)
//     cv.cvtColor(mat, hsv, cv.COLOR_RGBA2RGB); // Ensure no alpha channel
//     cv.cvtColor(hsv, hsv, cv.COLOR_RGB2HSV);

//     // 2. DEFINE "WHITE" RANGE
//     // In HSV, white has low saturation and high value.
//     // Lower bound: [0, 0, 180] (Low Sat, High Brightness)
//     // Upper bound: [180, 50, 255] (Includes slightly off-white)
//     let lowWhite = new cv.Mat(hsv.rows, hsv.cols, hsv.type(), [0, 0, 180, 0]);
//     let highWhite = new cv.Mat(hsv.rows, hsv.cols, hsv.type(), [180, 50, 255, 0]);

//     // 3. COLOR MASKING
//     // This creates a binary image where only 'White' pixels are 255 (White).
//     cv.inRange(hsv, lowWhite, highWhite, binary);
//     lowWhite.delete(); highWhite.delete();

//     // 4. CLEAN BORDERS
//     let w = binary.cols;
//     let h = binary.rows;
//     let margin = 6; 
//     let black = new cv.Scalar(0, 0, 0);
//     cv.rectangle(binary, new cv.Point(0, 0), new cv.Point(w, margin), black, -1);
//     cv.rectangle(binary, new cv.Point(0, h-margin), new cv.Point(w, h), black, -1);
//     cv.rectangle(binary, new cv.Point(0, 0), new cv.Point(margin, h), black, -1);
//     cv.rectangle(binary, new cv.Point(w-margin, 0), new cv.Point(w, h), black, -1);

//     // 5. FIND THE DIGIT BLOB
//     let contours = new cv.MatVector();
//     let hierarchy = new cv.Mat();
//     cv.findContours(binary, contours, hierarchy, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE);

//     let maxArea = 0;
//     let bestRect = null;
//     let imgArea = w * h;

//     for (let i = 0; i < contours.size(); ++i) {
//       let cnt = contours.get(i);
//       let rect = cv.boundingRect(cnt);
//       let area = cv.contourArea(cnt);
      
//       // Aspect ratio check: Digits are generally taller than wide
//       let aspect = rect.width / rect.height;
      
//       if (area > imgArea * 0.03 && area < imgArea * 0.85) {
//         if (aspect > 0.1 && aspect < 1.2) {
//            if (area > maxArea) {
//              maxArea = area;
//              bestRect = rect;
//            }
//         }
//       }
//     }

//     // 6. HIGH-RES CLEAN OUTPUT (60x60)
//     let result = new cv.Mat(60, 60, cv.CV_8UC1, new cv.Scalar(255)); // White Canvas

//     if (bestRect) {
//       let digitRoi = binary.roi(bestRect);
//       let targetH = 40;
//       let scale = targetH / digitRoi.rows;
//       let targetW = Math.round(digitRoi.cols * scale);
      
//       if (targetW > 50) targetW = 50; 
      
//       let scaled = new cv.Mat();
//       cv.resize(digitRoi, scaled, new cv.Size(targetW, targetH));

//       // Center and Invert (Draw Black on White)
//       let startX = Math.floor((60 - targetW) / 2);
//       let startY = Math.floor((60 - targetH) / 2);
      
//       for (let r = 0; r < targetH; r++) {
//         for (let c = 0; c < targetW; c++) {
//           if (scaled.ucharPtr(r, c)[0] > 128) {
//             result.ucharPtr(startY + r, startX + c)[0] = 0;
//           }
//         }
//       }
//       digitRoi.delete(); scaled.delete();
//     }

//     hsv.delete(); binary.delete(); contours.delete(); hierarchy.delete();
//     return result;

//   } catch(e) {
//     console.error(e);
//     return new cv.Mat(60, 60, cv.CV_8UC1, new cv.Scalar(255));
//   }
// }



// /**
//  * RECONSTRUCTION SOLVER (Final Optimized Version)
//  * 1. Uses Color Masking to isolate pure white digits.
//  * 2. Erases 15% of the cell borders to guarantee no grid bleed.
//  * 3. Centers the digit on a high-res 100x100 white canvas.
//  */
// function processCellForOCR(mat) {
//   let binary = new cv.Mat();
//   let hsv = new cv.Mat();
  
//   try {
//     // 1. Convert to HSV for precise color isolation
//     cv.cvtColor(mat, hsv, cv.COLOR_RGBA2RGB);
//     cv.cvtColor(hsv, hsv, cv.COLOR_RGB2HSV);

//     // 2. Strict White Mask
//     // Ignores the beige wood and red backgrounds entirely.
//     let lowWhite = new cv.Mat(hsv.rows, hsv.cols, hsv.type(), [0, 0, 180, 0]);
//     let highWhite = new cv.Mat(hsv.rows, hsv.cols, hsv.type(), [180, 50, 255, 0]);
//     cv.inRange(hsv, lowWhite, highWhite, binary);
//     lowWhite.delete(); highWhite.delete();

//     // 3. Aggressive Border Wipe
//     // Erases 15% of each edge to ensure grid lines are 100% gone.
//     let w = binary.cols;
//     let h = binary.rows;
//     let marginW = Math.floor(w * 0.15);
//     let marginH = Math.floor(h * 0.15);
//     let black = new cv.Scalar(0, 0, 0);
//     cv.rectangle(binary, new cv.Point(0, 0), new cv.Point(w, marginH), black, -1);
//     cv.rectangle(binary, new cv.Point(0, h - marginH), new cv.Point(w, h), black, -1);
//     cv.rectangle(binary, new cv.Point(0, 0), new cv.Point(marginW, h), black, -1);
//     cv.rectangle(binary, new cv.Point(w - marginW, 0), new cv.Point(w, h), black, -1);

//     // 4. Extract Largest Digit Blob
//     let contours = new cv.MatVector();
//     let hierarchy = new cv.Mat();
//     cv.findContours(binary, contours, hierarchy, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE);

//     let maxArea = 0;
//     let bestRect = null;
//     for (let i = 0; i < contours.size(); ++i) {
//       let area = cv.contourArea(contours.get(i));
//       let rect = cv.boundingRect(contours.get(i));
//       // Aspect ratio filter: digits are usually taller than they are wide
//       if (area > (w * h) * 0.02 && rect.height > rect.width * 0.5) {
//         if (area > maxArea) {
//           maxArea = area;
//           bestRect = rect;
//         }
//       }
//     }

//     // 5. High-Res Reconstruction (100x100)
//     // Tesseract performs significantly better on high-res, centered characters.
//     let canvasSize = 100;
//     let result = new cv.Mat(canvasSize, canvasSize, cv.CV_8UC1, new cv.Scalar(255));

//     if (bestRect) {
//       let digitRoi = binary.roi(bestRect);
//       // Resize digit to occupy 70% of the canvas height
//       let targetH = 70;
//       let scale = targetH / digitRoi.rows;
//       let targetW = Math.round(digitRoi.cols * scale);
      
//       let scaled = new cv.Mat();
//       cv.resize(digitRoi, scaled, new cv.Size(targetW, targetH));

//       // Center the black digit on the white background
//       let x = Math.floor((canvasSize - targetW) / 2);
//       let y = Math.floor((canvasSize - targetH) / 2);
//       for (let r = 0; r < targetH; r++) {
//         for (let c = 0; c < targetW; c++) {
//           if (scaled.ucharPtr(r, c)[0] > 128) {
//             result.ucharPtr(y + r, x + c)[0] = 0;
//           }
//         }
//       }
//       digitRoi.delete(); scaled.delete();
//     }

//     hsv.delete(); binary.delete(); contours.delete(); hierarchy.delete();
//     return result;

//   } catch(e) {
//     console.error(e);
//     return new cv.Mat(100, 100, cv.CV_8UC1, new cv.Scalar(255));
//   }
// }


/**
 * Original (classic) processCellForOCR: for greyscale, printed, or classic black-on-white digits.
 */
function processCellForOCR(cellMat) {
  // Tunable parameters (defaults; override via window.OCR_TUNE_*)
  const S_MAX = window.OCR_TUNE_S_MAX || 120;
  const V_MIN = window.OCR_TUNE_V_MIN || 150;
  const MARGIN_PCT = window.OCR_TUNE_MARGIN || 0.12;
  const ADAPTIVE_BLOCK = window.OCR_TUNE_ADAPTIVE_BLOCK || 15;
  const ADAPTIVE_C = window.OCR_TUNE_ADAPTIVE_C || 2;
  const DILATE_SIZE = window.OCR_TUNE_DILATE || 2;

  // Returns a 96x96 black-on-white, centered digit. If none detected -> white canvas.
  // Designed for images with white digits on colored tiles as well as classic dark digits.
  let src = new cv.Mat();
  let gray = new cv.Mat();
  let hsv = new cv.Mat();
  let maskWhite = new cv.Mat();
  let thrHigh = new cv.Mat();
  let merged = new cv.Mat();
  let work = new cv.Mat();
  try {
    // 1) Prepare source + grayscale
    cellMat.copyTo(src);
    if (src.channels() === 3 || src.channels() === 4) {
      cv.cvtColor(src, gray, cv.COLOR_RGBA2GRAY);
    } else {
      src.copyTo(gray);
    }
    // Contrast normalization for faint digits (fallback to raw gray if not available)
    let grayEq = new cv.Mat();
    try {
      cv.equalizeHist(gray, grayEq);
    } catch (e) {
      gray.copyTo(grayEq);
    }

    // 2) White-digit hypothesis (HSV mask + high grayscale threshold)
    cv.cvtColor(src, hsv, cv.COLOR_RGBA2RGB);
    cv.cvtColor(hsv, hsv, cv.COLOR_RGB2HSV);
    let lower = new cv.Mat(hsv.rows, hsv.cols, hsv.type(), [0, 0, V_MIN, 0]);
    let upper = new cv.Mat(hsv.rows, hsv.cols, hsv.type(), [180, S_MAX, 255, 0]);
    cv.inRange(hsv, lower, upper, maskWhite);
    lower.delete(); upper.delete();

    cv.threshold(grayEq, thrHigh, V_MIN, 255, cv.THRESH_BINARY);
    cv.bitwise_or(maskWhite, thrHigh, merged); // permissive: union of color and intensity

    // Small erosion to remove speckles
    let erodeKernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, new cv.Size(3, 3));
    cv.erode(merged, merged, erodeKernel);
    erodeKernel.delete();

    // Debug capture: maskWhite stage
    let debugMaskWhite = new cv.Mat();
    maskWhite.copyTo(debugMaskWhite);

    // 3) Fallbacks if OR-mask is too sparse: Otsu first, then adaptive
    let nonZero = cv.countNonZero(merged);
    console.log('Non-zero pixels after merge/erode:', nonZero, 'total:', merged.rows * merged.cols);
    let adaptiveUsed = false;
    let debugAdaptive = new cv.Mat();
    if (nonZero < (merged.rows * merged.cols) * 0.005) {
      // Otsu on equalized gray often recovers faint digits
      cv.threshold(grayEq, merged, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU);
      nonZero = cv.countNonZero(merged);
      if (nonZero < (merged.rows * merged.cols) * 0.005) {
        cv.adaptiveThreshold(
          grayEq, debugAdaptive, 255,
          cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY_INV,
          ADAPTIVE_BLOCK, ADAPTIVE_C
        );
        debugAdaptive.copyTo(merged);
        adaptiveUsed = true;
      } else {
        // For debug parity, compute adaptive even if not used
        cv.adaptiveThreshold(
          grayEq, debugAdaptive, 255,
          cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY_INV,
          ADAPTIVE_BLOCK, ADAPTIVE_C
        );
      }
    } else {
      // For debug, compute adaptive anyway if not used
      cv.adaptiveThreshold(
        grayEq, debugAdaptive, 255,
        cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY_INV,
        ADAPTIVE_BLOCK, ADAPTIVE_C
      );
    }

    // 4) Border cleanup and light closing
    let w = merged.cols, h = merged.rows;
    let margin = Math.max(3, Math.floor(Math.min(w, h) * MARGIN_PCT));
    let black = new cv.Scalar(0, 0, 0);
    cv.rectangle(merged, new cv.Point(0, 0), new cv.Point(w, margin), black, -1);
    cv.rectangle(merged, new cv.Point(0, h - margin), new cv.Point(w, h), black, -1);
    cv.rectangle(merged, new cv.Point(0, 0), new cv.Point(margin, h), black, -1);
    cv.rectangle(merged, new cv.Point(w - margin, 0), new cv.Point(w, h), black, -1);

    let k = cv.getStructuringElement(cv.MORPH_ELLIPSE, new cv.Size(3, 3));
    let debugClosed = new cv.Mat();
    cv.morphologyEx(merged, debugClosed, cv.MORPH_CLOSE, k);
    debugClosed.copyTo(merged);
    k.delete();

    // 5) Choose best blob (area + center proximity) and reconstruct to 96x96
    let contours = new cv.MatVector(), hierarchy = new cv.Mat();
    cv.findContours(merged, contours, hierarchy, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE);

    let bestRect = null;
    let bestScore = 0;
    let imgArea = w * h;
    let cx = w / 2, cy = h / 2;

    for (let i = 0; i < contours.size(); i++) {
      let cnt = contours.get(i);
      let rect = cv.boundingRect(cnt);
      let area = cv.contourArea(cnt);

      if (area < imgArea * 0.008 || area > imgArea * 0.60) continue;
      let aspect = rect.height / rect.width;
      if (aspect < 0.25 || aspect > 4.0) continue;

      let bx = rect.x + rect.width / 2;
      let by = rect.y + rect.height / 2;
      let dist = Math.hypot(bx - cx, by - cy);
      let score = area / (1 + dist);

      if (score > bestScore) {
        bestScore = score;
        bestRect = rect;
      }
    }

    let target = new cv.Mat(128, 128, cv.CV_8UC1, new cv.Scalar(255));
    let debugPreDilate = new cv.Mat();
    if (bestRect) {
      let roi = merged.roi(bestRect);
      // Fit with padding of 12px
      let pad = 12;
      let scale = Math.min((128 - 2 * pad) / roi.cols, (128 - 2 * pad) / roi.rows);
      let newW = Math.max(1, Math.round(roi.cols * scale));
      let newH = Math.max(1, Math.round(roi.rows * scale));
      cv.resize(roi, debugPreDilate, new cv.Size(newW, newH), 0, 0, cv.INTER_NEAREST);
      debugPreDilate.copyTo(work);
      roi.delete();

      let x = Math.floor((128 - newW) / 2);
      let y = Math.floor((128 - newH) / 2);

      // Slightly thicken strokes to improve OCR robustness
      {
        let autoSize = window.OCR_TUNE_DILATE || (Math.min(newW, newH) < 18 ? 3 : 2);
        let kd = cv.getStructuringElement(cv.MORPH_RECT, new cv.Size(autoSize, autoSize));
        cv.dilate(work, work, kd);
        kd.delete();
      }

      // Invert work (white digits -> black digits) and copy to target ROI using OpenCV
      cv.bitwise_not(work, work);
      let targetRoi = target.roi(new cv.Rect(x, y, newW, newH));
      work.copyTo(targetRoi);
      targetRoi.delete();
    }

    // Cleanup and return
    src.delete(); gray.delete(); grayEq.delete(); hsv.delete(); maskWhite.delete();
    thrHigh.delete(); merged.delete(); contours.delete(); hierarchy.delete();
    work.delete(); debugMaskWhite.delete(); debugAdaptive.delete(); debugClosed.delete(); debugPreDilate.delete();

    return target;

  } catch (e) {
    console.error(e);
    // Conservative fallback: simple Otsu (inverted to black-on-white)
    let simple = new cv.Mat(128, 128, cv.CV_8UC1, new cv.Scalar(255));
    if (cellMat.channels() === 3 || cellMat.channels() === 4) {
      cv.cvtColor(cellMat, simple, cv.COLOR_RGBA2GRAY);
    } else {
      cellMat.copyTo(simple);
    }
    cv.resize(simple, simple, new cv.Size(128, 128), 0, 0, cv.INTER_NEAREST);
    cv.threshold(simple, simple, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU);
    cv.bitwise_not(simple, simple);
    return simple;
  }
}

/**
 * processCellForWhiteDigitAndNoiseIsolation
 * For screens with white digits on solid backgrounds (red, beige).
 * Uses HSV to mask white digits, kills grid artifacts, closes cracks,
 * and centers/scales digit within a white (60x60) square for reliable OCR.
 */
function processCellForWhiteDigitAndNoiseIsolation(cellMat, targetSize = 60, margin = 8) {
  // Step 1: Normalize to a fixed size for consistent masking
  let norm = new cv.Mat();
  cv.resize(cellMat, norm, new cv.Size(70, 70), 0, 0, cv.INTER_AREA);

  // Step 2: HSV conversion, strict mask on white (low S, high V, any H)
  let hsv = new cv.Mat();
  cv.cvtColor(norm, hsv, cv.COLOR_RGBA2HSV);
  let lower = new cv.Mat(hsv.rows, hsv.cols, hsv.type(), [0, 0, 205]);
  let upper = new cv.Mat(hsv.rows, hsv.cols, hsv.type(), [180, 36, 255]);
  let whiteMask = new cv.Mat();
  cv.inRange(hsv, lower, upper, whiteMask);
  norm.delete(); hsv.delete(); lower.delete(); upper.delete();

  // Step 3: Morph close (repairs digit cracks), then erase grid lines horizontally/vertically
  let closed = new cv.Mat();
  let kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, new cv.Size(5, 5));
  cv.morphologyEx(whiteMask, closed, cv.MORPH_CLOSE, kernel);
  kernel.delete(); whiteMask.delete();

  // Remove grid lines with rectangular "open" ops on both axes
  let horKernel = cv.getStructuringElement(cv.MORPH_RECT, new cv.Size(14, 2));
  let vertKernel = cv.getStructuringElement(cv.MORPH_RECT, new cv.Size(2, 14));
  let gridArt = new cv.Mat();
  cv.morphologyEx(closed, gridArt, cv.MORPH_OPEN, horKernel);
  cv.morphologyEx(gridArt, gridArt, cv.MORPH_OPEN, vertKernel);
  cv.subtract(closed, gridArt, closed);
  horKernel.delete(); vertKernel.delete(); gridArt.delete();

  // Step 4: Center/scale digit in a new white canvas for Tesseract
  let contours = new cv.MatVector(), hierarchy = new cv.Mat();
  cv.findContours(closed, contours, hierarchy, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE);

  let result = cv.Mat.ones(targetSize, targetSize, cv.CV_8UC1);
  result.setTo(new cv.Scalar(255));

  // Robust: check for at least one valid, nontrivial contour; otherwise return white image immediately
  let validDigitDrawn = false;
  if (contours.size() > 0) {
    let maxIdx = 0, maxArea = 0;
    for (let i = 0; i < contours.size(); ++i) {
      const cnt = contours.get(i);
      const area = typeof cv.contourArea(cnt) === 'number' ? cv.contourArea(cnt) : 0;
      if (area > maxArea) { maxArea = area; maxIdx = i; }
    }
    let maxContour = contours.get(maxIdx);
    if (
      maxContour &&
      typeof cv.contourArea(maxContour) === 'number' &&
      cv.contourArea(maxContour) > 0
    ) {
      let rect = cv.boundingRect(maxContour);
      // Ensure rect is non-null, has all coordinates as finite numbers, and is within image bounds
      let validRect =
        rect &&
        Number.isFinite(rect.x) && Number.isFinite(rect.y) &&
        Number.isFinite(rect.width) && Number.isFinite(rect.height) &&
        rect.width > 0 && rect.height > 0 &&
        rect.x >= 0 && rect.y >= 0 &&
        rect.x + rect.width <= closed.cols &&
        rect.y + rect.height <= closed.rows;
      if (validRect) {
        let digitRoi = closed.roi(rect);
        // Confirm dimension logic
        let denomCols = digitRoi.cols || 1;
        let denomRows = digitRoi.rows || 1;
        if (denomCols > 0 && denomRows > 0) {
          let scale = Math.min(
            (targetSize - 2 * margin) / denomCols,
            (targetSize - 2 * margin) / denomRows
          );
          let newW = Math.max(1, Math.round(denomCols * scale));
          let newH = Math.max(1, Math.round(denomRows * scale));
          if (
            Number.isFinite(newW) && Number.isFinite(newH) &&
            newW > 0 && newH > 0 && newW <= targetSize && newH <= targetSize
          ) {
            let resized = new cv.Mat();
            cv.resize(digitRoi, resized, new cv.Size(newW, newH), 0, 0, cv.INTER_AREA);
            let x = Math.floor((targetSize - newW) / 2), y = Math.floor((targetSize - newH) / 2);
            if (
              Number.isFinite(x) && Number.isFinite(y) &&
              x >= 0 && y >= 0 &&
              x + newW <= targetSize && y + newH <= targetSize
            ) {
              let roi = result.roi(new cv.Rect(x, y, newW, newH));
              resized.copyTo(roi);
              digitRoi.delete(); resized.delete(); roi.delete();
              validDigitDrawn = true;
            } else {
              digitRoi.delete(); // clean up even when skipping
            }
          } else {
            digitRoi.delete();
          }
        } else {
          digitRoi.delete();
        }
      }
    }
  }
  closed.delete(); contours.delete(); hierarchy.delete();
  return result;
}

// Usage: in your OCR/segmentation code, dynamically select the appropriate processor:
// e.g.
// let ocrCell = cellType === 'white-digit' ? processCellForWhiteDigitAndNoiseIsolation(cellMat) : processCellForOCR(cellMat);
// This keeps old and new flows peacefully side-by-side.          cellSize - (2*gap)
// let ocrCell = cellType === 'white-digit' ? processCellForWhiteDigitAndNoiseIsolation(cellMat) : processCellForOCR(cellMat);
// This keeps old and new flows peacefully side-by-side.          cellSize - (2*gap)
            digitRoi.delete();
