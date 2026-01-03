/**
 * Sudoku Grid Detection and Segmentation with OpenCV.js
 * Exports: segmentSudokuGrid(imageElement, callback)
 *   - imageElement: <img> or <canvas> DOM element with image already loaded
 *   - callback: function(sudokuCellCanvases:Array[81], err, contourOverlayCanvas)
 */

function segmentSudokuGrid(imageElement, callback) {
  if (!window.cv || !window.cv.imread) {
    return callback(null, "OpenCV.js not loaded", null);
  }

  try {
    let src = cv.imread(imageElement);
    let gray = new cv.Mat();
    let bin = new cv.Mat();
    let morph = new cv.Mat();

    // Preprocess: grayscale, threshold, morphology
    cv.cvtColor(src, gray, cv.COLOR_RGBA2GRAY, 0);
    cv.adaptiveThreshold(gray, bin, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C,
                         cv.THRESH_BINARY_INV, 11, 2);
    let kernel = cv.getStructuringElement(cv.MORPH_RECT, new cv.Size(3,3));
    cv.morphologyEx(bin, morph, cv.MORPH_CLOSE, kernel);

    // Find grid contour (debug: first make overlay with all contours)
    let contours = new cv.MatVector();
    let hierarchy = new cv.Mat();
    cv.findContours(morph, contours, hierarchy, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE);
    let maxContour = null, maxArea = 0;

    // Overlay canvas for debug
    let overlayCanvas = document.createElement('canvas');
    overlayCanvas.width = src.cols;
    overlayCanvas.height = src.rows;
    let overlayCtx = overlayCanvas.getContext('2d');
    overlayCtx.drawImage(imageElement, 0, 0, src.cols, src.rows);

    for (let i = 0; i < contours.size(); i++) {
      let cnt = contours.get(i);
      let area = cv.contourArea(cnt);
      let color = (area > 0.6 * src.rows * src.cols) ? "red" : "#148ad7aa"; // highlight big ones
      cv.drawContours(src, contours, i, [0,200,255,255], 2, cv.LINE_8, hierarchy, 100);
      // Overlay draw for visual debug
      overlayCtx.beginPath();
      let points = [];
      for (let j = 0; j < cnt.data32S.length/2; j++) {
        let x = cnt.data32S[2*j], y = cnt.data32S[2*j+1];
        points.push({x, y});
      }
      if (points.length > 0) {
        overlayCtx.moveTo(points[0].x, points[0].y);
        for (let pt = 1; pt < points.length; pt++)
          overlayCtx.lineTo(points[pt].x, points[pt].y);
        overlayCtx.closePath();
        overlayCtx.strokeStyle = color;
        overlayCtx.lineWidth = 2.2;
        overlayCtx.stroke();
      }
      let peri = cv.arcLength(cnt, true);
      let approx = new cv.Mat();
      cv.approxPolyDP(cnt, approx, 0.04 * peri, true);
      if (area > maxArea && approx.rows === 4) {
        maxContour = approx.clone(); maxArea = area;
      }
      approx.delete(); cnt.delete();
    }

    // No grid found
    if (!maxContour) {
      src.delete(); gray.delete(); bin.delete(); morph.delete();
      contours.delete(); hierarchy.delete();
      return callback(null, "Sudoku grid could not be detected. Try a clearer shot.", overlayCanvas);
    }

    // Draw final debug overlay contour
    if (maxContour) {
      overlayCtx.beginPath();
      overlayCtx.moveTo(maxContour.data32S[0], maxContour.data32S[1]);
      for (let i = 1; i < 4; i++)
        overlayCtx.lineTo(maxContour.data32S[i*2], maxContour.data32S[i*2+1]);
      overlayCtx.closePath();
      overlayCtx.strokeStyle = "#f35735";
      overlayCtx.lineWidth = 4;
      overlayCtx.stroke();
    }

    // Perspective transform using corner order
    let points = [];
    for (let i = 0; i < 4; i++)
      points.push({ x: maxContour.data32S[i*2], y: maxContour.data32S[i*2+1] });
    points.sort((a, b) => a.y - b.y);
    let [p1, p2] = points.slice(0,2), [p3, p4] = points.slice(2,4);
    let tl = p1.x < p2.x ? p1 : p2;
    let tr = p1.x < p2.x ? p2 : p1;
    let bl = p3.x < p4.x ? p3 : p4;
    let br = p3.x < p4.x ? p4 : p3;

    let gridSize = 324;
    let srcTri = cv.matFromArray(4, 1, cv.CV_32FC2, [
      tl.x, tl.y, tr.x, tr.y, br.x, br.y, bl.x, bl.y
    ]);
    let dstTri = cv.matFromArray(4, 1, cv.CV_32FC2, [
      0, 0, gridSize, 0, gridSize, gridSize, 0, gridSize
    ]);
    let M = cv.getPerspectiveTransform(srcTri, dstTri);
    let warped = new cv.Mat();
    cv.warpPerspective(gray, warped, M, new cv.Size(gridSize, gridSize));

    // Segment grid into 81 cell canvases
    let cellSize = Math.floor(gridSize / 9);
    let cells = [];
    for (let r = 0; r < 9; r++) {
      for (let c = 0; c < 9; c++) {
        let x = c * cellSize, y = r * cellSize;
        let cell = warped.roi(new cv.Rect(x, y, cellSize, cellSize));
        let cellCanvas = document.createElement('canvas');
        cellCanvas.width = cellSize; cellCanvas.height = cellSize;
        cv.imshow(cellCanvas, cell);
        cells.push(cellCanvas);
        cell.delete();
      }
    }

    // Cleanup
    src.delete(); gray.delete(); bin.delete(); morph.delete();
    contours.delete(); hierarchy.delete(); maxContour.delete();
    srcTri.delete(); dstTri.delete(); M.delete(); warped.delete();

    callback(cells, null, overlayCanvas);

  } catch (e) {
    callback(null, "OpenCV error: " + e, null);
  }
}
