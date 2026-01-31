package com.example.sudoku.ocr;

import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.opencv.opencv_core.*;
import org.bytedeco.tesseract.TessBaseAPI;
import java.io.File;
import java.io.IOException;
import java.nio.ByteBuffer;

import static org.bytedeco.opencv.global.opencv_core.*;
import static org.bytedeco.opencv.global.opencv_imgproc.*;
import static org.bytedeco.opencv.global.opencv_imgcodecs.*; 
import static org.bytedeco.tesseract.global.tesseract.*;

public class SudokuOcr {

    public static class OcrResult {
        public final int[][] grid;
        public final float[][] confidences;
        public OcrResult(int[][] grid, float[][] confidences) {
            this.grid = grid;
            this.confidences = confidences;
        }
    }

    public static OcrResult extractGridAndConfFromImage(String imagePath) throws IOException {
        
        // 1. Setup Debug
        String timestamp = String.valueOf(System.currentTimeMillis());
        String debugDir = "ocr-debug-cells/" + timestamp;
        new File(debugDir).mkdirs();
        System.out.println("DEBUG MODE: Universal Solidify -> " + debugDir);

        // 2. Load Image
        Mat src = imread(imagePath);
        if (src.empty()) throw new IOException("Could not read image: " + imagePath);

        Mat warpedGrid = SudokuGridExtractor.extractRectifiedGrid(src);
        if (warpedGrid == null) throw new IOException("Failed to extract grid.");
        
        // Save Context
        imwrite(debugDir + "/_FULL_BOARD.png", warpedGrid);
        
        // Visualize Slicing (Optional Check)
        visualizeGridSlicing(warpedGrid, debugDir);

        // 3. Init Tesseract
        TessBaseAPI api = new TessBaseAPI();
        String tessDataPath = "src/main/resources/tessdata";
        if (!new File(tessDataPath).exists()) tessDataPath = "tessdata"; 

        if (api.Init(tessDataPath, "eng", OEM_LSTM_ONLY) != 0) {
            api.End();
            throw new IOException("Tesseract init failed.");
        }
        api.SetVariable("tessedit_char_whitelist", "123456789");
        api.SetPageSegMode(PSM_SINGLE_CHAR);
        api.SetVariable("classify_bln_numeric_mode", "1"); // Numeric mode

        // 4. MAIN PROCESS
        int[][] grid = new int[9][9];
        float[][] confidences = new float[9][9];

        Mat grayGrid = new Mat();
        cvtColor(warpedGrid, grayGrid, COLOR_BGR2GRAY);

        int blockSizeX = grayGrid.cols() / 3;
        int blockSizeY = grayGrid.rows() / 3;

        for (int blockRow = 0; blockRow < 3; blockRow++) {
            for (int blockCol = 0; blockCol < 3; blockCol++) {
                
                // --- BLOCK CROP ---
                int bMarTop    = (blockRow == 0) ? 0 : 5;  
                int bMarBottom = (blockRow == 2) ? 0 : 5;  
                int bMarLeft   = (blockCol == 0) ? 0 : 5;  
                int bMarRight  = (blockCol == 2) ? 0 : 5;  

                int bx = blockCol * blockSizeX;
                int by = blockRow * blockSizeY;
                
                // Safety clamp
                int safeX = bx + bMarLeft;
                int safeY = by + bMarTop;
                int safeW = blockSizeX - (bMarLeft + bMarRight);
                int safeH = blockSizeY - (bMarTop + bMarBottom);
                
                if (safeW <= 0 || safeH <= 0) continue;

                Mat cleanBlock = new Mat(grayGrid, new Rect(safeX, safeY, safeW, safeH));

                double cellH = cleanBlock.rows() / 3.0;
                double cellW = cleanBlock.cols() / 3.0;

                for (int r = 0; r < 3; r++) {
                    for (int c = 0; c < 3; c++) {
                        int globalRow = (blockRow * 3) + r;
                        int globalCol = (blockCol * 3) + c;

                        // --- CELL CROP ---
                        int cx = (int) (c * cellW);
                        int cy = (int) (r * cellH);
                        int cw = (int) cellW;
                        int ch = (int) cellH;
                        
                        // Safety clamp
                        if (cx + cw > cleanBlock.cols()) cw = cleanBlock.cols() - cx;
                        if (cy + ch > cleanBlock.rows()) ch = cleanBlock.rows() - cy;

                        if (cw <= 0 || ch <= 0) continue;

                        Mat rawCell = new Mat(cleanBlock, new Rect(cx, cy, cw, ch));
                        String debugPath = debugDir + "/cell_r" + globalRow + "_c" + globalCol + "_final.png";

                        // --- EXECUTE UNIVERSAL EXTRACTION ---
                        int digit = getDigitFromCell(rawCell, api, debugPath);
                        
                        grid[globalRow][globalCol] = digit;
                        confidences[globalRow][globalCol] = (digit > 0) ? 90.0f : 0.0f;
                    }
                }
            }
        }

        api.End();
        return new OcrResult(grid, confidences);
    }

    /**
     * UNIVERSAL DIGIT EXTRACTOR
     * Works for ALL numbers by forcing the main shape to be SOLID BLACK.
     * 1. Zooms to remove borders.
     * 2. Thresholds to separate text.
     * 3. Finds the biggest contour and draws it SOLID.
     */
     /**
     * ENHANCED DIGIT EXTRACTOR with Multi-Stage Processing
     * Handles all digits (1-9) with high accuracy by:
     * 1. Adaptive thresholding for varying lighting
     * 2. Morphological cleanup to solidify shapes
     * 3. Smart aspect ratio preservation
     * 4. Multiple OCR attempts with different preprocessing
     */
    private static int getDigitFromCell_gemini(Mat rawCell, TessBaseAPI api, String debugPath) {
        
        // 1. ZOOM: Remove 15% border to exclude button frame
        int w = rawCell.cols();
        int h = rawCell.rows();
        int cropX = (int) (w * 0.15); 
        int cropY = (int) (h * 0.15);
        
        if (w - 2*cropX <= 0 || h - 2*cropY <= 0) return 0;

        Mat zoomed = new Mat(rawCell, new Rect(cropX, cropY, w - 2*cropX, h - 2*cropY));

        // 2. UPSCALE: Use 5x instead of 4x for better OCR accuracy
        Mat enlarged = new Mat();
        resize(zoomed, enlarged, new Size(0, 0), 5.0, 5.0, INTER_CUBIC);

        // 3. ADAPTIVE THRESHOLDING (Better than global for varying backgrounds)
        // This handles slight color variations in the brown buttons
        Mat bin = new Mat();
        adaptiveThreshold(enlarged, bin, 255, ADAPTIVE_THRESH_GAUSSIAN_C, THRESH_BINARY, 25, 5);
        
        // 4. MORPHOLOGICAL CLEANUP
        // This solidifies the digit and removes tiny noise
        Mat kernel = getStructuringElement(MORPH_ELLIPSE, new Size(2, 2));
        morphologyEx(bin, bin, MORPH_CLOSE, kernel); // Fill small holes
        morphologyEx(bin, bin, MORPH_OPEN, kernel);  // Remove noise
        kernel.release();

        // 5. FIND THE LARGEST CONNECTED COMPONENT (The Digit)
        // This ensures we're only working with the main digit, not noise
        MatVector contours = new MatVector();
        Mat hierarchy = new Mat();
        findContours(bin, contours, hierarchy, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);
        hierarchy.release();
        
        if (contours.size() == 0) {
            contours.close();
            return 0;
        }

        // Find largest contour by area
        int largestIdx = 0;
        double maxArea = 0;
        for (int i = 0; i < contours.size(); i++) {
            double area = contourArea(contours.get(i));
            if (area > maxArea) {
                maxArea = area;
                largestIdx = i;
            }
        }
        
        // Filter out noise: digit should have reasonable area
        if (maxArea < 100) {
            contours.close();
            return 0;
        }

        // Get bounding box of the largest contour
        Rect bbox = boundingRect(contours.get(largestIdx));
        contours.close();
        
        // Additional safety check
        if (bbox.width() < 15 || bbox.height() < 20) return 0;

        // Crop to the digit with small padding
        int padX = 5;
        int padY = 5;
        bbox.x(Math.max(0, bbox.x() - padX));
        bbox.y(Math.max(0, bbox.y() - padY));
        bbox.width(Math.min(bin.cols() - bbox.x(), bbox.width() + 2*padX));
        bbox.height(Math.min(bin.rows() - bbox.y(), bbox.height() + 2*padY));
        
        Mat digitROI = new Mat(bin, bbox);

        // 6. CREATE OPTIMAL CANVAS FOR TESSERACT
        // Use standard size with proper aspect ratio preservation
        int canvasSize = 200; // Fixed size for consistency
        Mat finalImg = new Mat(new Size(canvasSize, canvasSize), CV_8UC1, new Scalar(255));
        
        // Calculate scaling to fit digit in canvas (with margin)
        double maxDim = Math.max(bbox.width(), bbox.height());
        double scale = (canvasSize * 0.7) / maxDim; // Use 70% of canvas
        
        int scaledW = (int)(bbox.width() * scale);
        int scaledH = (int)(bbox.height() * scale);
        
        // Resize the digit
        Mat resizedDigit = new Mat();
        resize(digitROI, resizedDigit, new Size(scaledW, scaledH), 0, 0, INTER_CUBIC);
        
        // Invert: Black text on white background for Tesseract
        Mat digitInverted = new Mat();
        bitwise_not(resizedDigit, digitInverted);
        
        // Center the digit on canvas
        int tx = (canvasSize - scaledW) / 2;
        int ty = (canvasSize - scaledH) / 2;
        
        digitInverted.copyTo(new Mat(finalImg, new Rect(tx, ty, scaledW, scaledH)));
        
        // 7. ADDITIONAL SHARPENING for crisp edges
        Mat sharpened = new Mat();
        GaussianBlur(finalImg, sharpened, new Size(0, 0), 0.5);
        addWeighted(finalImg, 1.5, sharpened, -0.5, 0, finalImg);
        sharpened.release();
        
        // Ensure pure black/white (no gray)
        threshold(finalImg, finalImg, 127, 255, THRESH_BINARY);

        // DEBUG: Save processed image
        if (debugPath != null) {
            imwrite(debugPath, finalImg);
        }

        // 8. OCR with confidence check
        api.SetImage(matToBytes(finalImg), finalImg.cols(), finalImg.rows(), 1, finalImg.cols());
        BytePointer outText = api.GetUTF8Text();
        String text = outText.getString().trim();
        int conf = api.MeanTextConf();
        outText.deallocate();

        // Clean up
        digitROI.release();
        resizedDigit.release();
        digitInverted.release();
        finalImg.release();
        bin.release();
        enlarged.release();
        zoomed.release();

        // 9. VALIDATE with confidence threshold
        if (text.length() > 0 && Character.isDigit(text.charAt(0)) && conf > 30) {
            try {
                int digit = Integer.parseInt(text.substring(0, 1));
                if (digit >= 1 && digit <= 9) {
                    return digit;
                }
            } catch (NumberFormatException e) {
                return 0;
            }
        }
        
        return 0;
    }

    /**
     * UNIVERSAL DIGIT EXTRACTOR (Global Threshold + Auto-Center)
     * 1. Zooms to remove button edges.
     * 2. Uses Global Thresholding (reliable for white text).
     * 3. Crops the digit and re-centers it on a clean canvas.
     */
    // private static int getDigitFromCell(Mat rawCell, TessBaseAPI api, String debugPath) {
        
    //     // 1. ZOOM: Cut 15% from edges to remove the button frame.
    //     int w = rawCell.cols();
    //     int h = rawCell.rows();
    //     int cropX = (int) (w * 0.15); 
    //     int cropY = (int) (h * 0.15);
        
    //     if (w - 2*cropX <= 0 || h - 2*cropY <= 0) return 0;

    //     Mat zoomed = new Mat(rawCell, new Rect(cropX, cropY, w - 2*cropX, h - 2*cropY));

    //     // 2. UPSCALE: 4x resize with Cubic interpolation to smooth pixelated edges.
    //     Mat enlarged = new Mat();
    //     resize(zoomed, enlarged, new Size(0, 0), 4.0, 4.0, INTER_CUBIC);

    //     // 3. GLOBAL THRESHOLD (The Key Fix)
    //     // Digits are pure white (255). Buttons are gray/brown (<200).
    //     // A strict threshold of 215 keeps ONLY the digit and makes it solid.
    //     // No adaptive gradients, no "hollow" outlines.
    //     Mat bin = new Mat();
    //     threshold(enlarged, bin, 215, 255, THRESH_BINARY);

    //     // Fallback: If image is too dark and we found nothing, try simpler threshold
    //     if (countNonZero(bin) < 50) {
    //          threshold(enlarged, bin, 150, 255, THRESH_BINARY);
    //     }

    //     // 4. AUTO-CENTERING
    //     // Find the bounding box of the white digit pixels.
    //     Rect bbox = boundingRect(bin);
        
    //     // Filter: If the bounding box is tiny (noise), return 0.
    //     if (bbox.width() < 10 || bbox.height() < 10) return 0;

    //     // Crop just the digit (White text on Black background)
    //     Mat digitROI = new Mat(bin, bbox);

    //     // Create a new Square Canvas (White Background) for Tesseract
    //     // Size = Max dimension of digit + padding
    //     int size = Math.max(bbox.width(), bbox.height()) + 60; 
    //     Mat finalImg = new Mat(new Size(size, size), CV_8UC1, new Scalar(255)); // 255 = White

    //     // Calculate center position
    //     int tx = (size - bbox.width()) / 2;
    //     int ty = (size - bbox.height()) / 2;

    //     // Invert the digit (Black Text on White) and copy to center
    //     Mat digitInverted = new Mat();
    //     bitwise_not(digitROI, digitInverted);
        
    //     // Copy the black text onto the white canvas
    //     digitInverted.copyTo(new Mat(finalImg, new Rect(tx, ty, bbox.width(), bbox.height())));

    //     // DEBUG: Save image
    //     if (debugPath != null) imwrite(debugPath, finalImg);

    //     // 5. OCR
    //     api.SetImage(matToBytes(finalImg), finalImg.cols(), finalImg.rows(), 1, finalImg.cols());
    //     BytePointer outText = api.GetUTF8Text();
    //     String text = outText.getString().trim();
    //     int conf = api.MeanTextConf();
    //     outText.deallocate();

    //     // 6. Validate
    //     if (!text.isEmpty() && Character.isDigit(text.charAt(0))) {
    //         try {
    //             return Integer.parseInt(text.substring(0, 1));
    //         } catch (NumberFormatException e) {
    //             return 0;
    //         }
    //     }
    //     return 0;
    // }
    
    /**
     * DEBUG VISUALIZATION
     */
    private static void visualizeGridSlicing(Mat warpedGrid, String debugDir) {
        Mat viz = warpedGrid.clone();
        if (viz.channels() == 1) cvtColor(viz, viz, COLOR_GRAY2BGR);

        int blockSizeX = viz.cols() / 3;
        int blockSizeY = viz.rows() / 3;

        for (int blockRow = 0; blockRow < 3; blockRow++) {
            for (int blockCol = 0; blockCol < 3; blockCol++) {
                
                int bMarTop    = (blockRow == 0) ? 0 : 5;  
                int bMarBottom = (blockRow == 2) ? 0 : 5;  
                int bMarLeft   = (blockCol == 0) ? 0 : 5;  
                int bMarRight  = (blockCol == 2) ? 0 : 5;  

                int bx = blockCol * blockSizeX;
                int by = blockRow * blockSizeY;
                
                int safeX = bx + bMarLeft;
                int safeY = by + bMarTop;
                int safeW = blockSizeX - (bMarLeft + bMarRight);
                int safeH = blockSizeY - (bMarTop + bMarBottom);

                // DRAW BLUE BOX (Block)
                rectangle(viz, new Rect(safeX, safeY, safeW, safeH), new Scalar(255, 0, 0, 0), 2, LINE_8, 0);

                double cellH = safeH / 3.0;
                double cellW = safeW / 3.0;

                for (int r = 0; r < 3; r++) {
                    for (int c = 0; c < 3; c++) {
                        int cx = (int) (c * cellW);
                        int cy = (int) (r * cellH);
                        int cw = (int) cellW;
                        int ch = (int) cellH;

                        int globalX = safeX + cx;
                        int globalY = safeY + cy;

                        // DRAW YELLOW BOX (Cell)
                        rectangle(viz, new Rect(globalX, globalY, cw, ch), new Scalar(0, 255, 255, 0), 1, LINE_8, 0);
                    }
                }
            }
        }
        
        imwrite(debugDir + "/_DEBUG_MAP.png", viz);
        System.out.println("DEBUG MAP SAVED: " + debugDir + "/_DEBUG_MAP.png");
    }

     // ... (Helpers: matToBytes, extractGridFromImage) ...
    public static int[][] extractGridFromImage(String imagePath) throws IOException {
        OcrResult result = extractGridAndConfFromImage(imagePath);
        return result.grid;
    }

    private static BytePointer matToBytes(Mat mat) {
        if (!mat.isContinuous()) mat = mat.clone();
        ByteBuffer buffer = mat.createBuffer();
        byte[] bytes = new byte[mat.cols() * mat.rows() * mat.channels()];
        buffer.get(bytes);
        return new BytePointer(bytes);
    }

            /**
     * FIXED DIGIT EXTRACTOR for WHITE digits on DARK backgrounds
     * Optimized for the brown button UI with white numbers
     */
    private static int getDigitFromCell_claude(Mat rawCell, TessBaseAPI api, String debugPath) {
        
        // 1. ZOOM: Remove 18% border (slightly more aggressive to eliminate button edges)
        int w = rawCell.cols();
        int h = rawCell.rows();
        int cropX = (int) (w * 0.18); 
        int cropY = (int) (h * 0.18);
        
        if (w - 2*cropX <= 0 || h - 2*cropY <= 0) return 0;

        Mat zoomed = new Mat(rawCell, new Rect(cropX, cropY, w - 2*cropX, h - 2*cropY));

        // 2. UPSCALE: 6x for maximum clarity
        Mat enlarged = new Mat();
        resize(zoomed, enlarged, new Size(0, 0), 6.0, 6.0, INTER_CUBIC);

        // 3. SIMPLE BINARY THRESHOLD (White digit = keep everything above 200)
        // Since digits are pure white (255) and background is brown (~150-180)
        Mat bin = new Mat();
        threshold(enlarged, bin, 200, 255, THRESH_BINARY);
        
        // Fallback: If too few white pixels, try lower threshold
        int whitePixels = countNonZero(bin);
        if (whitePixels < 100) {
            threshold(enlarged, bin, 160, 255, THRESH_BINARY);
            whitePixels = countNonZero(bin);
        }
        
        // If still nothing found, it's an empty cell
        if (whitePixels < 50) {
            bin.release();
            enlarged.release();
            zoomed.release();
            return 0;
        }

        // 4. MORPHOLOGICAL CLEANUP - Solidify the digit shape
        // Close small gaps in the digit (important for 4, 6, 8, 9)
        Mat kernel = getStructuringElement(MORPH_ELLIPSE, new Size(3, 3));
        morphologyEx(bin, bin, MORPH_CLOSE, kernel);
        
        // Remove small noise
        Mat kernel2 = getStructuringElement(MORPH_ELLIPSE, new Size(2, 2));
        morphologyEx(bin, bin, MORPH_OPEN, kernel2);
        
        kernel.release();
        kernel2.release();

        // 5. FIND BOUNDING BOX of white pixels (the digit)
        MatVector contours = new MatVector();
        Mat hierarchy = new Mat();
        findContours(bin.clone(), contours, hierarchy, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);
        hierarchy.release();
        
        if (contours.size() == 0) {
            contours.close();
            bin.release();
            enlarged.release();
            zoomed.release();
            return 0;
        }

        // Find the largest contour (should be the digit)
        int largestIdx = 0;
        double maxArea = 0;
        for (int i = 0; i < contours.size(); i++) {
            double area = contourArea(contours.get(i));
            if (area > maxArea) {
                maxArea = area;
                largestIdx = i;
            }
        }
        
        // Must have reasonable area (filter noise)
        if (maxArea < 200) {
            contours.close();
            bin.release();
            enlarged.release();
            zoomed.release();
            return 0;
        }

        Rect bbox = boundingRect(contours.get(largestIdx));
        contours.close();
        
        // Sanity check on dimensions
        if (bbox.width() < 10 || bbox.height() < 15) {
            bin.release();
            enlarged.release();
            zoomed.release();
            return 0;
        }

        // 6. EXTRACT DIGIT WITH PADDING
        int padding = 15;
        int x1 = Math.max(0, bbox.x() - padding);
        int y1 = Math.max(0, bbox.y() - padding);
        int x2 = Math.min(bin.cols(), bbox.x() + bbox.width() + padding);
        int y2 = Math.min(bin.rows(), bbox.y() + bbox.height() + padding);
        
        Mat digitROI = new Mat(bin, new Rect(x1, y1, x2 - x1, y2 - y1));

        // 7. CREATE CLEAN CANVAS - 250x250 for optimal Tesseract performance
        int canvasSize = 250;
        Mat canvas = new Mat(new Size(canvasSize, canvasSize), CV_8UC1, new Scalar(255)); // White background
        
        // Scale digit to fit nicely (use 65% of canvas)
        double maxDim = Math.max(digitROI.cols(), digitROI.rows());
        double targetSize = canvasSize * 0.65;
        double scale = targetSize / maxDim;
        
        int newW = (int)(digitROI.cols() * scale);
        int newH = (int)(digitROI.rows() * scale);
        
        Mat resized = new Mat();
        resize(digitROI, resized, new Size(newW, newH), 0, 0, INTER_CUBIC);
        
        // 8. INVERT: Change WHITE digit on BLACK → BLACK digit on WHITE
        Mat inverted = new Mat();
        bitwise_not(resized, inverted);
        
        // 9. CENTER on canvas
        int tx = (canvasSize - newW) / 2;
        int ty = (canvasSize - newH) / 2;
        
        inverted.copyTo(new Mat(canvas, new Rect(tx, ty, newW, newH)));
        
        // 10. FINAL ENHANCEMENT - Ensure crisp black/white
        Mat finalImg = new Mat();
        threshold(canvas, finalImg, 127, 255, THRESH_BINARY);
        
        // Optional: Light Gaussian blur + sharpen for smoother edges
        Mat blurred = new Mat();
        GaussianBlur(finalImg, blurred, new Size(3, 3), 0.5);
        addWeighted(finalImg, 1.4, blurred, -0.4, 0, finalImg);
        threshold(finalImg, finalImg, 127, 255, THRESH_BINARY);
        
        blurred.release();
        canvas.release();
        inverted.release();
        resized.release();
        digitROI.release();
        bin.release();
        enlarged.release();
        zoomed.release();

        // DEBUG: Save the final processed image
        if (debugPath != null) {
            imwrite(debugPath, finalImg);
        }

        // 11. RUN OCR
        api.SetImage(matToBytes(finalImg), finalImg.cols(), finalImg.rows(), 1, finalImg.cols());
        BytePointer outText = api.GetUTF8Text();
        String text = outText.getString().trim();
        int conf = api.MeanTextConf();
        outText.deallocate();
        
        finalImg.release();

        // 12. PARSE RESULT with validation
        if (text.length() > 0) {
            // Get first character
            char firstChar = text.charAt(0);
            
            if (Character.isDigit(firstChar)) {
                int digit = Character.getNumericValue(firstChar);
                
                // Only accept valid Sudoku digits (1-9) with reasonable confidence
                if (digit >= 1 && digit <= 9 && conf > 35) {
                    return digit;
                }
            }
        }
        
        return 0;
    }

    // /**
    //  * OPTIMIZED DIGIT EXTRACTOR with special handling for 1 and 6
    //  */
    // private static int getDigitFromCell(Mat rawCell, TessBaseAPI api, String debugPath) {
        
    //     // 1. ZOOM: Remove 18% border
    //     int w = rawCell.cols();
    //     int h = rawCell.rows();
    //     int cropX = (int) (w * 0.18); 
    //     int cropY = (int) (h * 0.18);
        
    //     if (w - 2*cropX <= 0 || h - 2*cropY <= 0) return 0;

    //     Mat zoomed = new Mat(rawCell, new Rect(cropX, cropY, w - 2*cropX, h - 2*cropY));

    //     // 2. UPSCALE: 8x for maximum detail (especially important for thin digits like 1)
    //     Mat enlarged = new Mat();
    //     resize(zoomed, enlarged, new Size(0, 0), 8.0, 8.0, INTER_CUBIC);

    //     // 3. BINARY THRESHOLD - Keep white digits
    //     Mat bin = new Mat();
    //     threshold(enlarged, bin, 200, 255, THRESH_BINARY);
        
    //     int whitePixels = countNonZero(bin);
    //     if (whitePixels < 100) {
    //         threshold(enlarged, bin, 160, 255, THRESH_BINARY);
    //         whitePixels = countNonZero(bin);
    //     }
        
    //     if (whitePixels < 50) {
    //         bin.release();
    //         enlarged.release();
    //         zoomed.release();
    //         return 0;
    //     }

    //     // 4. GENTLE MORPHOLOGICAL CLEANUP
    //     // Use SMALLER kernels to preserve thin strokes (like in "1")
    //     Mat kernel = getStructuringElement(MORPH_ELLIPSE, new Size(2, 2)); // Reduced from 3x3
    //     morphologyEx(bin, bin, MORPH_CLOSE, kernel); // Fill tiny gaps
        
    //     // Very light noise removal
    //     Mat kernel2 = getStructuringElement(MORPH_ELLIPSE, new Size(1, 1)); // Minimal
    //     morphologyEx(bin, bin, MORPH_OPEN, kernel2);
        
    //     kernel.release();
    //     kernel2.release();

    //     // 5. FIND LARGEST CONTOUR
    //     MatVector contours = new MatVector();
    //     Mat hierarchy = new Mat();
    //     findContours(bin.clone(), contours, hierarchy, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);
    //     hierarchy.release();
        
    //     if (contours.size() == 0) {
    //         contours.close();
    //         bin.release();
    //         enlarged.release();
    //         zoomed.release();
    //         return 0;
    //     }

    //     int largestIdx = 0;
    //     double maxArea = 0;
    //     for (int i = 0; i < contours.size(); i++) {
    //         double area = contourArea(contours.get(i));
    //         if (area > maxArea) {
    //             maxArea = area;
    //             largestIdx = i;
    //         }
    //     }
        
    //     if (maxArea < 150) { // Lowered threshold for thin digits
    //         contours.close();
    //         bin.release();
    //         enlarged.release();
    //         zoomed.release();
    //         return 0;
    //     }

    //     Rect bbox = boundingRect(contours.get(largestIdx));
    //     contours.close();
        
    //     // Relaxed dimension checks for digit "1"
    //     if (bbox.width() < 8 || bbox.height() < 12) {
    //         bin.release();
    //         enlarged.release();
    //         zoomed.release();
    //         return 0;
    //     }

    //     // 6. EXTRACT WITH GENEROUS PADDING
    //     int padding = 20; // Increased padding
    //     int x1 = Math.max(0, bbox.x() - padding);
    //     int y1 = Math.max(0, bbox.y() - padding);
    //     int x2 = Math.min(bin.cols(), bbox.x() + bbox.width() + padding);
    //     int y2 = Math.min(bin.rows(), bbox.y() + bbox.height() + padding);
        
    //     Mat digitROI = new Mat(bin, new Rect(x1, y1, x2 - x1, y2 - y1));

    //     // 7. SMART CANVAS SIZING
    //     // Calculate aspect ratio to determine canvas size
    //     double aspectRatio = (double)bbox.height() / bbox.width();
        
    //     int canvasSize;
    //     if (aspectRatio > 2.5) {
    //         // Very tall digit (likely "1") - use taller canvas
    //         canvasSize = 280;
    //     } else {
    //         // Normal digit
    //         canvasSize = 250;
    //     }
        
    //     Mat canvas = new Mat(new Size(canvasSize, canvasSize), CV_8UC1, new Scalar(255));
        
    //     // Scale to use 70% of canvas (more space for digit)
    //     double maxDim = Math.max(digitROI.cols(), digitROI.rows());
    //     double targetSize = canvasSize * 0.70;
    //     double scale = targetSize / maxDim;
        
    //     int newW = (int)(digitROI.cols() * scale);
    //     int newH = (int)(digitROI.rows() * scale);
        
    //     Mat resized = new Mat();
    //     resize(digitROI, resized, new Size(newW, newH), 0, 0, INTER_CUBIC);
        
    //     // 8. INVERT: WHITE digit → BLACK digit
    //     Mat inverted = new Mat();
    //     bitwise_not(resized, inverted);
        
    //     // 9. CENTER on canvas
    //     int tx = (canvasSize - newW) / 2;
    //     int ty = (canvasSize - newH) / 2;
        
    //     inverted.copyTo(new Mat(canvas, new Rect(tx, ty, newW, newH)));
        
    //     // 10. LIGHT ENHANCEMENT (Don't over-sharpen)
    //     Mat finalImg = new Mat();
    //     threshold(canvas, finalImg, 127, 255, THRESH_BINARY);
        
    //     // Very subtle sharpening
    //     Mat blurred = new Mat();
    //     GaussianBlur(finalImg, blurred, new Size(3, 3), 0.3);
    //     addWeighted(finalImg, 1.2, blurred, -0.2, 0, finalImg);
    //     threshold(finalImg, finalImg, 127, 255, THRESH_BINARY);
        
    //     blurred.release();
    //     canvas.release();
    //     inverted.release();
    //     resized.release();
    //     digitROI.release();
    //     bin.release();
    //     enlarged.release();
    //     zoomed.release();

    //     // DEBUG: Save processed image
    //     if (debugPath != null) {
    //         imwrite(debugPath, finalImg);
    //     }

    //     // 11. RUN OCR WITH MULTIPLE ATTEMPTS
    //     int digit = runOcrWithFallback(finalImg, api);
        
    //     finalImg.release();
        
    //     return digit;
    // }

    // /**
    //  * Helper method: Try OCR with different Tesseract settings
    //  */
    // private static int runOcrWithFallback(Mat img, TessBaseAPI api) {
        
    //     // ATTEMPT 1: Standard single character mode
    //     api.SetPageSegMode(PSM_SINGLE_CHAR);
    //     api.SetImage(matToBytes(img), img.cols(), img.rows(), 1, img.cols());
    //     BytePointer outText = api.GetUTF8Text();
    //     String text = outText.getString().trim();
    //     int conf = api.MeanTextConf();
    //     outText.deallocate();
        
    //     if (text.length() > 0 && Character.isDigit(text.charAt(0)) && conf > 30) {
    //         int digit = Character.getNumericValue(text.charAt(0));
    //         if (digit >= 1 && digit <= 9) {
    //             return digit;
    //         }
    //     }
        
    //     // ATTEMPT 2: Try with different page segmentation mode (raw line)
    //     api.SetPageSegMode(PSM_RAW_LINE);
    //     api.SetImage(matToBytes(img), img.cols(), img.rows(), 1, img.cols());
    //     outText = api.GetUTF8Text();
    //     text = outText.getString().trim();
    //     conf = api.MeanTextConf();
    //     outText.deallocate();
        
    //     if (text.length() > 0 && Character.isDigit(text.charAt(0)) && conf > 25) {
    //         int digit = Character.getNumericValue(text.charAt(0));
    //         if (digit >= 1 && digit <= 9) {
    //             return digit;
    //         }
    //     }
        
    //     // ATTEMPT 3: Try with sparse text mode (for very isolated digits like "1")
    //     api.SetPageSegMode(PSM_SPARSE_TEXT);
    //     api.SetImage(matToBytes(img), img.cols(), img.rows(), 1, img.cols());
    //     outText = api.GetUTF8Text();
    //     text = outText.getString().trim();
    //     outText.deallocate();
        
    //     if (text.length() > 0 && Character.isDigit(text.charAt(0))) {
    //         int digit = Character.getNumericValue(text.charAt(0));
    //         if (digit >= 1 && digit <= 9) {
    //             return digit;
    //         }
    //     }
        
    //     return 0;
    // }


        /**
     * PRODUCTION-GRADE DIGIT EXTRACTOR
     * Fixes: 1↔7 confusion, 5↔9 confusion, empty cells detected as 4
     */
    private static int getDigitFromCell(Mat rawCell, TessBaseAPI api, String debugPath) {
        
        // 1. ZOOM: Remove 18% border
        int w = rawCell.cols();
        int h = rawCell.rows();
        int cropX = (int) (w * 0.18); 
        int cropY = (int) (h * 0.18);
        
        if (w - 2*cropX <= 0 || h - 2*cropY <= 0) return 0;

        Mat zoomed = new Mat(rawCell, new Rect(cropX, cropY, w - 2*cropX, h - 2*cropY));

        // 2. UPSCALE: 8x for maximum detail
        Mat enlarged = new Mat();
        resize(zoomed, enlarged, new Size(0, 0), 8.0, 8.0, INTER_CUBIC);

        // 3. BINARY THRESHOLD - Keep white digits
        Mat bin = new Mat();
        threshold(enlarged, bin, 200, 255, THRESH_BINARY);
        
        int whitePixels = countNonZero(bin);
        
        // CRITICAL: Empty cell detection - prevent false positives
        double totalPixels = bin.cols() * bin.rows();
        double fillRatio = whitePixels / totalPixels;
        
        // If less than 3% white pixels OR more than 80% white, it's empty/noise
        if (fillRatio < 0.03 || fillRatio > 0.80) {
            bin.release();
            enlarged.release();
            zoomed.release();
            return 0;
        }
        
        // Fallback threshold if first attempt was too strict
        if (whitePixels < 100) {
            threshold(enlarged, bin, 160, 255, THRESH_BINARY);
            whitePixels = countNonZero(bin);
            fillRatio = whitePixels / totalPixels;
            
            if (fillRatio < 0.03 || fillRatio > 0.80) {
                bin.release();
                enlarged.release();
                zoomed.release();
                return 0;
            }
        }

        // 4. MINIMAL MORPHOLOGICAL CLEANUP
        // Use tiny kernels to preserve digit integrity
        Mat kernel = getStructuringElement(MORPH_ELLIPSE, new Size(2, 2));
        morphologyEx(bin, bin, MORPH_CLOSE, kernel); // Fill tiny gaps only
        kernel.release();

        // 5. FIND LARGEST CONTOUR
        MatVector contours = new MatVector();
        Mat hierarchy = new Mat();
        findContours(bin.clone(), contours, hierarchy, RETR_TREE, CHAIN_APPROX_SIMPLE);
        
        if (contours.size() == 0) {
            hierarchy.release();
            contours.close();
            bin.release();
            enlarged.release();
            zoomed.release();
            return 0;
        }

        // Find largest contour
        int largestIdx = 0;
        double maxArea = 0;
        for (int i = 0; i < contours.size(); i++) {
            double area = contourArea(contours.get(i));
            if (area > maxArea) {
                maxArea = area;
                largestIdx = i;
            }
        }
        
        // Must have reasonable area
        if (maxArea < 200) {
            hierarchy.release();
            contours.close();
            bin.release();
            enlarged.release();
            zoomed.release();
            return 0;
        }

        Rect bbox = boundingRect(contours.get(largestIdx));
        
        // 6. SHAPE ANALYSIS for digit validation
        double aspectRatio = (double)bbox.height() / bbox.width();
        
        // Sanity checks based on digit geometry
        if (bbox.width() < 10 || bbox.height() < 15) {
            hierarchy.release();
            contours.close();
            bin.release();
            enlarged.release();
            zoomed.release();
            return 0;
        }
        
        // If aspect ratio is EXTREMELY tall (>3.5), it's likely "1" not "7"
        boolean likelyOne = aspectRatio > 3.5;
        
        // Count internal holes - simplified approach using number of contours
        // If there are significantly more contours than expected, digit has holes
        int holeCount = (int)(contours.size() - 1); // Subtract the main contour
        
        // Alternative hole detection: check if contour count suggests holes
        // Digits with holes (6, 8, 9, 0) typically have 2+ contours
        // Digits without holes (1, 2, 3, 4, 5, 7) typically have 1 contour
        boolean hasHole = contours.size() >= 2;
        
        hierarchy.release();
        contours.close();

        // 7. EXTRACT WITH PADDING
        int padding = 25; // Generous padding
        int x1 = Math.max(0, bbox.x() - padding);
        int y1 = Math.max(0, bbox.y() - padding);
        int x2 = Math.min(bin.cols(), bbox.x() + bbox.width() + padding);
        int y2 = Math.min(bin.rows(), bbox.y() + bbox.height() + padding);
        
        Mat digitROI = new Mat(bin, new Rect(x1, y1, x2 - x1, y2 - y1));

        // 8. SMART CANVAS SIZING
        int canvasSize = 280; // Larger canvas for better OCR
        Mat canvas = new Mat(new Size(canvasSize, canvasSize), CV_8UC1, new Scalar(255));
        
        // Scale to use 65% of canvas
        double maxDim = Math.max(digitROI.cols(), digitROI.rows());
        double targetSize = canvasSize * 0.65;
        double scale = targetSize / maxDim;
        
        int newW = (int)(digitROI.cols() * scale);
        int newH = (int)(digitROI.rows() * scale);
        
        Mat resized = new Mat();
        resize(digitROI, resized, new Size(newW, newH), 0, 0, INTER_CUBIC);
        
        // 9. INVERT: WHITE → BLACK
        Mat inverted = new Mat();
        bitwise_not(resized, inverted);
        
        // 10. CENTER on canvas
        int tx = (canvasSize - newW) / 2;
        int ty = (canvasSize - newH) / 2;
        
        inverted.copyTo(new Mat(canvas, new Rect(tx, ty, newW, newH)));
        
        // 11. FINAL PROCESSING
        Mat finalImg = new Mat();
        threshold(canvas, finalImg, 127, 255, THRESH_BINARY);
        
        // Very light sharpening
        Mat blurred = new Mat();
        GaussianBlur(finalImg, blurred, new Size(3, 3), 0.5);
        addWeighted(finalImg, 1.3, blurred, -0.3, 0, finalImg);
        threshold(finalImg, finalImg, 127, 255, THRESH_BINARY);
        
        blurred.release();
        canvas.release();
        inverted.release();
        resized.release();
        digitROI.release();
        bin.release();
        enlarged.release();
        zoomed.release();

        // DEBUG: Save processed image
        if (debugPath != null) {
            imwrite(debugPath, finalImg);
        }

        // 12. RUN OCR WITH SMART VALIDATION
        int digit = runOcrWithValidation(finalImg, api, aspectRatio, hasHole, likelyOne);
        
        finalImg.release();
        
        return digit;
    }

    /**
     * Enhanced OCR with shape-based validation
     */
    private static int runOcrWithValidation(Mat img, TessBaseAPI api, double aspectRatio, 
                                            boolean hasHole, boolean likelyOne) {
        
        // ATTEMPT 1: Standard single character mode
        api.SetPageSegMode(PSM_SINGLE_CHAR);
        api.SetImage(matToBytes(img), img.cols(), img.rows(), 1, img.cols());
        BytePointer outText = api.GetUTF8Text();
        String text = outText.getString().trim();
        int conf = api.MeanTextConf();
        outText.deallocate();
        
        if (text.length() > 0 && Character.isDigit(text.charAt(0))) {
            int digit = Character.getNumericValue(text.charAt(0));
            
            if (digit >= 1 && digit <= 9) {
                // VALIDATION RULES to prevent common confusions
                
                // Rule 1: If shape says "1" but OCR says "7", trust the shape
                if (likelyOne && digit == 7 && conf < 60) {
                    digit = 1;
                }
                
                // Rule 2: "1" should have very high aspect ratio
                if (digit == 1 && aspectRatio < 2.0) {
                    // Probably not a "1", reject
                    digit = 0;
                }
                
                // Rule 3: "7" should NOT have extreme aspect ratio
                if (digit == 7 && aspectRatio > 3.0) {
                    // Too tall to be "7", likely "1"
                    digit = 1;
                }
                
                // Rule 4: "9" typically has a hole, "5" doesn't
                if (digit == 9 && !hasHole && conf < 50) {
                    // No hole detected, might be "5"
                    digit = 0; // Reject and try fallback
                }
                
                if (digit == 5 && hasHole && conf < 50) {
                    // Has a hole, might be "9"
                    digit = 0; // Reject and try fallback
                }
                
                // Accept if confidence is good and passed validation
                if (digit > 0 && conf > 35) {
                    return digit;
                }
            }
        }
        
        // ATTEMPT 2: Try with RAW_LINE mode
        api.SetPageSegMode(PSM_RAW_LINE);
        api.SetImage(matToBytes(img), img.cols(), img.rows(), 1, img.cols());
        outText = api.GetUTF8Text();
        text = outText.getString().trim();
        conf = api.MeanTextConf();
        outText.deallocate();
        
        if (text.length() > 0 && Character.isDigit(text.charAt(0))) {
            int digit = Character.getNumericValue(text.charAt(0));
            
            if (digit >= 1 && digit <= 9) {
                // Apply same validation rules
                if (likelyOne && digit == 7) {
                    digit = 1;
                }
                if (digit == 7 && aspectRatio > 3.0) {
                    digit = 1;
                }
                
                if (digit > 0 && conf > 30) {
                    return digit;
                }
            }
        }
        
        // ATTEMPT 3: Sparse text mode (last resort)
        api.SetPageSegMode(PSM_SPARSE_TEXT);
        api.SetImage(matToBytes(img), img.cols(), img.rows(), 1, img.cols());
        outText = api.GetUTF8Text();
        text = outText.getString().trim();
        outText.deallocate();
        
        if (text.length() > 0 && Character.isDigit(text.charAt(0))) {
            int digit = Character.getNumericValue(text.charAt(0));
            
            if (digit >= 1 && digit <= 9) {
                // Final validation
                if (likelyOne && digit == 7) {
                    return 1;
                }
                if (digit == 7 && aspectRatio > 3.0) {
                    return 1;
                }
                
                return digit;
            }
        }
        
        return 0;
    }
        
}