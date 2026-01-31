package com.example.sudoku.ocr;

import org.bytedeco.javacpp.FloatPointer;
import org.bytedeco.javacpp.indexer.IntRawIndexer;
import org.bytedeco.opencv.global.opencv_imgcodecs;
import org.bytedeco.opencv.global.opencv_imgproc;
import org.bytedeco.opencv.opencv_core.*;

import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.List;

import static org.bytedeco.opencv.global.opencv_core.*;
import static org.bytedeco.opencv.global.opencv_imgproc.*;

public class SudokuGridExtractor {

    public static void main(String[] args) {
        if (args.length < 2) {
            System.out.println("Usage: java com.example.sudoku.ocr.SudokuGridExtractor <input_image> <output_image>");
            return;
        }
        boolean success = extractSudokuGridFromScreenshot(args[0], args[1]);
        System.out.println("Extraction " + (success ? "SUCCESS" : "FAILED"));
    }

    public static boolean extractSudokuGridFromScreenshot(String inputPath, String outputPath) {
        Mat src = opencv_imgcodecs.imread(inputPath);
        if (src.empty()) {
            System.err.println("Image not found: " + inputPath);
            return false;
        }

        Mat grid = extractRectifiedGrid(src);
        if (grid != null) {
            return opencv_imgcodecs.imwrite(outputPath, grid);
        }
        return false;
    }

    /**
     * NEW STRATEGY: Tile Clustering
     * 1. Find all small square "cells".
     * 2. Remove outliers (too small/large/wide).
     * 3. Group them by vertical proximity.
     * 4. The largest group is the 9x9 board.
     */
    public static Mat extractRectifiedGrid(Mat src) {
        // 1. Preprocess
        Mat gray = new Mat();
        if (src.channels() == 3 || src.channels() == 4) {
            cvtColor(src, gray, COLOR_BGR2GRAY);
        } else {
            src.copyTo(gray);
        }

        // Heavy Blur to kill wood texture (Keep only strong tile shapes)
        Mat blurred = new Mat();
        GaussianBlur(gray, blurred, new Size(11, 11), 0);

        // Adaptive Threshold
        Mat thresh = new Mat();
        adaptiveThreshold(blurred, thresh, 255, ADAPTIVE_THRESH_GAUSSIAN_C, THRESH_BINARY_INV, 51, 5);

        // 2. Find ALL Contours (Candidate Cells)
        MatVector contours = new MatVector();
        findContours(thresh, contours, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);

        List<Rect> validCells = new ArrayList<>();
        double minCellH = src.rows() / 30.0; // Cell must be at least ~1/30th of screen height
        double maxCellH = src.rows() / 5.0;  // Cell cannot be huge

        for (long i = 0; i < contours.size(); i++) {
            Mat cnt = contours.get(i);
            Rect rect = boundingRect(cnt);

            // Filter 1: Size
            if (rect.height() < minCellH || rect.height() > maxCellH) continue;
            
            // Filter 2: Aspect Ratio (Must be roughly square 0.7 - 1.3)
            double ratio = (double) rect.width() / rect.height();
            if (ratio < 0.7 || ratio > 1.3) continue;

            // Filter 3: Area consistency
            // (Optional, but helps remove noise dots)
            if (rect.width() * rect.height() < 200) continue; 

            validCells.add(rect);
        }

        if (validCells.isEmpty()) {
            System.err.println("No valid cell-like shapes found.");
            return null;
        }

        // 3. Cluster Separation (Board vs Bottom Buttons)
        // Sort cells by Y coordinate (Top to Bottom)
        Collections.sort(validCells, Comparator.comparingInt(Rect::y));

        List<List<Rect>> clusters = new ArrayList<>();
        List<Rect> currentCluster = new ArrayList<>();
        currentCluster.add(validCells.get(0));
        
        // If vertical gap between cells is large, start a new cluster
        int gapThreshold = validCells.get(0).height(); // Gap > 1 cell height = Split

        for (int i = 1; i < validCells.size(); i++) {
            Rect prev = validCells.get(i - 1);
            Rect curr = validCells.get(i);
            
            // Compare Y distance
            if ((curr.y() - (prev.y() + prev.height())) > gapThreshold) {
                // Gap detected! Push old cluster and start new one
                clusters.add(new ArrayList<>(currentCluster));
                currentCluster.clear();
            }
            currentCluster.add(curr);
        }
        clusters.add(currentCluster);

        // 4. Identify the Board Cluster
        // The Board will be the cluster with the MOST cells (usually ~81)
        List<Rect> bestCluster = null;
        int maxCount = 0;
        
        for (List<Rect> cluster : clusters) {
            // Heuristic: Board cluster usually has > 20 cells
            if (cluster.size() > maxCount) {
                maxCount = cluster.size();
                bestCluster = cluster;
            }
        }

        if (bestCluster == null || bestCluster.size() < 10) {
            System.err.println("Could not find a cluster of cells large enough to be a board.");
            return null;
        }

        // 5. Compute Bounding Box of the Best Cluster
        int minX = Integer.MAX_VALUE;
        int minY = Integer.MAX_VALUE;
        int maxX = Integer.MIN_VALUE;
        int maxY = Integer.MIN_VALUE;

        for (Rect r : bestCluster) {
            if (r.x() < minX) minX = r.x();
            if (r.y() < minY) minY = r.y();
            if (r.x() + r.width() > maxX) maxX = r.x() + r.width();
            if (r.y() + r.height() > maxY) maxY = r.y() + r.height();
        }

        // This 'boardRect' effectively wraps all the tiles of the board
        // We construct the 4 corners of this box
        Point2fVector corners = new Point2fVector(4);
        corners.put(0, new Point2f(minX, minY));          // TL
        corners.put(1, new Point2f(maxX, minY));          // TR
        corners.put(2, new Point2f(maxX, maxY));          // BR
        corners.put(3, new Point2f(minX, maxY));          // BL

        // 6. Warp
        return warpToFlatGrid(src, corners);
    }

    private static Mat warpToFlatGrid(Mat src, Point2fVector corners) {
        float[] srcPts = {
            corners.get(0).x(), corners.get(0).y(),
            corners.get(1).x(), corners.get(1).y(),
            corners.get(2).x(), corners.get(2).y(),
            corners.get(3).x(), corners.get(3).y()
        };
        float[] dstPts = { 0, 0, 450, 0, 450, 450, 0, 450 };

        Mat srcMat = new Mat(4, 2, CV_32F, new FloatPointer(srcPts));
        Mat dstMat = new Mat(4, 2, CV_32F, new FloatPointer(dstPts));

        Mat perspectiveMatrix = getPerspectiveTransform(srcMat, dstMat);
        Mat warped = new Mat();
        warpPerspective(src, warped, perspectiveMatrix, new Size(450, 450));

        return warped;
    }
}