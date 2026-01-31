import cv2
import pytesseract
import numpy as np
from typing import List, Tuple, Dict, Optional
import os

class HybridRefinedDetector:
    """
    HYBRID REFINED SUDOKU DETECTOR
    
    Strategy:
    1. Use HoughLinesP to find approximate line positions (robust)
    2. Refine each line using pixel-level analysis (accurate)
    3. Extract exact finite segments from pixel data
    4. Calculate corners from refined segments
    
    This combines the robustness of Hough with pixel-perfect accuracy.
    """
    
    def __init__(self, image_path: str):
        self.image = cv2.imread(image_path)
        if self.image is None:
            raise ValueError(f"Could not load image from {image_path}")
        self.gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
        self.hsv = cv2.cvtColor(self.image, cv2.COLOR_BGR2HSV)
        
        self.coarse_region = None
        self.grid_rotation = 0.0
        self.h_dividers = []
        self.v_dividers = []
        self.grid_corners = None
    
    # def find_sudoku_grid(self) -> np.ndarray:
    #     """Main detection pipeline."""
    #     print("=" * 70)
    #     print("HYBRID REFINED SUDOKU DETECTOR")
    #     print("=" * 70)
        
    #     print("\nSTAGE 1: Find Grid Region")
    #     self.coarse_region = self._find_grid_region()
    #     print(f"✓ Region found")
        
    #     print("\nSTAGE 2: Detect Rotation")
    #     self.grid_rotation = self._detect_rotation()
    #     print(f"✓ Rotation: {self.grid_rotation:.2f}°")
        
    #     print("\nSTAGE 3: Find & Refine Divider Lines")
    #     self._find_and_refine_dividers()
    #     #self._find_grid_lines_via_projection()
    #     print(f"✓ Found {len(self.h_dividers)} horizontal, {len(self.v_dividers)} vertical dividers")
        
    #     print("\nSTAGE 4: Calculate Grid Corners")
    #     self.grid_corners = self._calculate_corners()
    #     print(f"✓ Corners calculated")
        
    #     return self.grid_corners
    
    # def find_sudoku_grid(self) -> np.ndarray:
    #     """Main detection pipeline with Fallback."""
    #     print("=" * 70)
    #     print("HYBRID REFINED SUDOKU DETECTOR")
    #     print("=" * 70)
        
    #     print("\nSTAGE 1: Find Grid Region")
    #     self.coarse_region = self._find_grid_region()
        
    #     print("\nSTAGE 2: Attempting Blob/Cell Detection (Strategy A)")
    #     # TRY BLOB DETECTION FIRST (Best for perspective/trapezoids)
    #     blob_corners = self._find_grid_via_blobs()
        
    #     if blob_corners is not None:
    #         print("✓ Blob detection SUCCESS! Grid found via cells.")
    #         self.grid_corners = blob_corners
            
    #         # Optional: Calculate rotation from these corners just for visualization
    #         self.grid_rotation = 0.0 # Placeholder, or calculate from top edge angle
    #         return self.grid_corners
            
    #     print("\n⚠ Blob detection failed/insufficient. Switching to Line Strategy.")
        
    #     print("\nSTAGE 2B: Line/Divider Detection (Strategy B)")
    #     self.grid_rotation = self._detect_rotation()
    #     self._find_and_refine_dividers() # This is your old logic
        
    #     print("\nSTAGE 3: Calculate Grid Corners from Lines")
    #     self.grid_corners = self._calculate_corners()
        
    #     return self.grid_corners
    
    def _find_grid_region(self) -> Dict:
        """Stage 1: Find approximate grid region."""
        _, thresh1 = cv2.threshold(self.gray, 120, 255, cv2.THRESH_BINARY)
        lower_light = np.array([0, 0, 140])
        upper_light = np.array([180, 60, 255])
        thresh2 = cv2.inRange(self.hsv, lower_light, upper_light)
        combined = cv2.bitwise_and(thresh1, thresh2)
        
        kernel = np.ones((7, 7), np.uint8)
        combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel, iterations=2)
        combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel, iterations=1)
        
        contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            raise ValueError("No grid region found")
        
        largest = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(largest)
        
        margin = 10
        x = max(0, x - margin)
        y = max(0, y - margin)
        w = min(self.image.shape[1] - x, w + 2 * margin)
        h = min(self.image.shape[0] - y, h + 2 * margin)
        
        return {'x': x, 'y': y, 'width': w, 'height': h}
    
    def _detect_rotation(self) -> float:
        """Stage 2: Detect grid rotation angle."""
        x, y = self.coarse_region['x'], self.coarse_region['y']
        w, h = self.coarse_region['width'], self.coarse_region['height']
        roi_gray = self.gray[y:y+h, x:x+w]
        
        edges = cv2.Canny(cv2.GaussianBlur(roi_gray, (5, 5), 0), 50, 150)
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=50, 
                               minLineLength=w//4, maxLineGap=20)
        
        if lines is None:
            return 0.0
        
        angles = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
            
            if angle > 90: angle -= 180
            if angle < -90: angle += 180
            
            if abs(angle) < 30:
                angles.append(angle)
            elif abs(angle - 90) < 30:
                angles.append(angle - 90)
            elif abs(angle + 90) < 30:
                angles.append(angle + 90)
        
        if not angles:
            return 0.0
        
        median_angle = np.median(angles)
        if abs(median_angle) > 25:
            return 0.0
        
        return median_angle
    
    # def _find_and_refine_dividers(self):
    #     """
    #     Stage 3: Find dividers using Hough, then refine pixel-level.
        
    #     KEY INSIGHT: Use Hough for robust detection, then refine locally.
    #     """
    #     x, y = self.coarse_region['x'], self.coarse_region['y']
    #     w, h = self.coarse_region['width'], self.coarse_region['height']
    #     roi_gray = self.gray[y:y+h, x:x+w]
        
    #     # Edge detection
    #     edges1 = cv2.Canny(cv2.GaussianBlur(roi_gray, (3, 3), 0), 30, 100)
    #     edges2 = cv2.Canny(cv2.GaussianBlur(roi_gray, (5, 5), 0), 50, 150)
    #     edges = cv2.bitwise_or(edges1, edges2)
        
    #     kernel = np.ones((2, 2), np.uint8)
    #     edges = cv2.dilate(edges, kernel, iterations=1)
        
    #     # Detect lines with Hough
    #     lines = cv2.HoughLinesP(edges, rho=1, theta=np.pi/180, threshold=50,
    #                             minLineLength=min(w, h) // 4, maxLineGap=20)
        
    #     if lines is None or len(lines) == 0:
    #         raise ValueError("No lines detected")
        
    #     # Expected angles
    #     expected_h_angle = self.grid_rotation
    #     expected_v_angle = self.grid_rotation + 90
        
    #     def normalize_angle(a):
    #         while a > 90: a -= 180
    #         while a < -90: a += 180
    #         return a
        
    #     expected_h_angle = normalize_angle(expected_h_angle)
    #     expected_v_angle = normalize_angle(expected_v_angle)
        
    #     h_candidates = []
    #     v_candidates = []
    #     angle_tolerance = 15
        
    #     # Classify lines
    #     for line in lines:
    #         x1, y1, x2, y2 = line[0]
            
    #         line_angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
    #         line_angle = normalize_angle(line_angle)
            
    #         length = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
    #         if length < min(w, h) / 5:
    #             continue
            
    #         angle_diff_h = abs(line_angle - expected_h_angle)
    #         angle_diff_v = abs(line_angle - expected_v_angle)
            
    #         if angle_diff_h > 90: angle_diff_h = 180 - angle_diff_h
    #         if angle_diff_v > 90: angle_diff_v = 180 - angle_diff_v
            
    #         # Measure thickness by checking perpendicular pixels
    #         thickness = self._measure_thickness(roi_gray, x1, y1, x2, y2)
            
    #         if angle_diff_h < angle_tolerance:
    #             h_candidates.append({
    #                 'segment': (x1, y1, x2, y2),
    #                 'thickness': thickness,
    #                 'length': length,
    #                 'angle': line_angle
    #             })
    #         elif angle_diff_v < angle_tolerance:
    #             v_candidates.append({
    #                 'segment': (x1, y1, x2, y2),
    #                 'thickness': thickness,
    #                 'length': length,
    #                 'angle': line_angle
    #             })
        
    #     print(f"  Initial: {len(h_candidates)} horizontal, {len(v_candidates)} vertical candidates")
        
    #     # Select 2 best in each direction
    #     self.h_dividers = self._select_2_internal_dividers(h_candidates, 'horizontal', w, h)
    #     self.v_dividers = self._select_2_internal_dividers(v_candidates, 'vertical', w, h)
        
    #     # Refine each selected divider
    #     print(f"  Refining divider segments...")
    #     self.h_dividers = [self._refine_segment(d, roi_gray) for d in self.h_dividers]
    #     self.v_dividers = [self._refine_segment(d, roi_gray) for d in self.v_dividers]
    
    def _find_and_refine_dividers(self):
        """
        FINITE SEGMENT CLUSTERING STRATEGY
        1. Find all line segments (probabilistic).
        2. Cluster segments that look like they belong to the same line.
        3. Merge them to find the true START and END of the ink.
        4. Allow each line to have its own angle (handles perspective).
        """
        x_off, y_off = self.coarse_region['x'], self.coarse_region['y']
        w, h = self.coarse_region['width'], self.coarse_region['height']
        roi = self.gray[y_off:y_off+h, x_off:x_off+w]
        
        # 1. Strong Edge Detection
        edges = cv2.Canny(roi, 50, 150, apertureSize=3)
        
        # 2. HoughLinesP (Returns FINITE segments: x1, y1, x2, y2)
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=50, 
                                minLineLength=h//10, maxLineGap=h//10)
        
        if lines is None: raise ValueError("No lines found")

        # 3. Cluster Segments into "Verticals" and "Horizontals"
        v_clusters = [] # List of lists of segments
        h_clusters = [] 
        
        for line in lines:
            x1, y1, x2, y2 = line[0]
            angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
            
            # Normalize angle
            if angle < -45: angle += 180
            elif angle > 135: angle -= 180
            
            # Vertical: near 90 or -90. Horizontal: near 0.
            if 45 < abs(angle) < 135: # Vertical
                # Check which existing cluster this belongs to
                mid_x = (x1 + x2) / 2
                matched = False
                for cluster in v_clusters:
                    # If mean X of cluster is close to this segment's X
                    cluster_x = np.mean([(s[0]+s[2])/2 for s in cluster])
                    if abs(cluster_x - mid_x) < w * 0.05: # 5% tolerance
                        cluster.append((x1, y1, x2, y2))
                        matched = True
                        break
                if not matched:
                    v_clusters.append([(x1, y1, x2, y2)])
                    
            elif abs(angle) < 45: # Horizontal
                mid_y = (y1 + y2) / 2
                matched = False
                for cluster in h_clusters:
                    cluster_y = np.mean([(s[1]+s[3])/2 for s in cluster])
                    if abs(cluster_y - mid_y) < h * 0.05:
                        cluster.append((x1, y1, x2, y2))
                        matched = True
                        break
                if not matched:
                    h_clusters.append([(x1, y1, x2, y2)])

        # 4. Merge Clusters into Single FINITE Lines
        def merge_cluster(cluster, is_vertical):
            # Find the extreme points (min/max)
            # x1, y1, x2, y2
            all_x = [s[0] for s in cluster] + [s[2] for s in cluster]
            all_y = [s[1] for s in cluster] + [s[3] for s in cluster]
            
            # Fit a line to get accurate slant
            # [vx, vy, x, y] = cv2.fitLine(points, ...)
            # For simplicity, we just take the extremes
            if is_vertical:
                # Sort by Y to find top and bottom
                min_y, max_y = min(all_y), max(all_y)
                # Find X corresponding to min_y and max_y (average X)
                avg_x = int(np.mean(all_x))
                # Refined: A slight slant is better. 
                # Take average x of top-most points and average x of bottom-most points
                return (avg_x, min_y, avg_x, max_y) # Simplified vertical
            else:
                min_x, max_x = min(all_x), max(all_x)
                avg_y = int(np.mean(all_y))
                return (min_x, avg_y, max_x, avg_y)

        # Convert clusters to "Best Lines"
        final_v = []
        for cluster in v_clusters:
            # Filter small noise clusters
            length = max([s[3] for s in cluster]) - min([s[1] for s in cluster])
            if length > h * 0.3: # Must be at least 30% of height
                final_v.append(merge_cluster(cluster, True))
                
        final_h = []
        for cluster in h_clusters:
            length = max([s[2] for s in cluster]) - min([s[0] for s in cluster])
            if length > w * 0.3:
                final_h.append(merge_cluster(cluster, False))

        # 5. SELECT INNER # LINES
        # Find the 2 verticals closest to 1/3 and 2/3 width
        # Find the 2 horizontals closest to 1/3 and 2/3 height
        
        def get_inner_pair(lines, size):
            if len(lines) < 2: return lines
            # Sort by position (X for vert, Y for horiz)
            lines.sort(key=lambda l: (l[0] + l[2])/2 if l[1]!=l[3] else (l[1]+l[3])/2)
            
            # Ideally index 1 and 2 if we found 4 lines (borders + inners)
            # But simpler: calculate distance to center
            center = size / 2
            # Sort by distance to center
            lines.sort(key=lambda l: abs(((l[0] if l[1]!=l[3] else l[1]) - center)))
            # The two closest to center are usually the inner grid lines
            return lines[:2]

        self.v_dividers = [{'segment': s} for s in get_inner_pair(final_v, w)]
        self.h_dividers = [{'segment': s} for s in get_inner_pair(final_h, h)]
        
        print(f"✓ Found {len(self.v_dividers)} finite vertical inner lines")
        print(f"✓ Found {len(self.h_dividers)} finite horizontal inner lines")
    
    # def _find_grid_via_blobs(self) -> Optional[np.ndarray]:
    #     """
    #     STRATEGY 2: BLOB DETECTION (Robust to 'borderless' & 'thick' grids)
    #     Instead of finding lines, we find the white squares (cells).
    #     If we find enough squares, their convex hull IS the grid.
    #     """
    #     print("  Attempting Blob/Contour Detection...")
        
    #     # 1. Preprocess: Gaussian Blur + Adaptive Threshold
    #     # We use the raw gray image from stage 1
    #     x_off, y_off = self.coarse_region['x'], self.coarse_region['y']
    #     w, h = self.coarse_region['width'], self.coarse_region['height']
    #     roi = self.gray[y_off:y_off+h, x_off:x_off+w]
        
    #     blur = cv2.GaussianBlur(roi, (5, 5), 0)
    #     # INVERSE threshold because we want WHITE cells to be the foreground contours
    #     thresh = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
    #                                   cv2.THRESH_BINARY_INV, 11, 2)
        
    #     # 2. Find Contours
    #     contours, _ = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        
    #     # 3. Filter for "Cell-like" blobs
    #     potential_cells = []
    #     min_area = (w * h) / (81 * 4) # Allow small cells (1/4th of expected size)
    #     max_area = (w * h) / 9        # Max size (1/9th of grid)
        
    #     for cnt in contours:
    #         area = cv2.contourArea(cnt)
    #         if area < min_area or area > max_area:
    #             continue
            
    #         # Check if square-ish (4 corners)
    #         peri = cv2.arcLength(cnt, True)
    #         approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
            
    #         # Allow 4 corners, but also slightly noisy squares (up to 6 vertices)
    #         if 4 <= len(approx) <= 6:
    #             potential_cells.append(approx)

    #     print(f"  Found {len(potential_cells)} potential cell blobs")

    #     # 4. Construct Grid from Blobs
    #     # If we found at least 15 cells (approx 20% of board), we can rely on this
    #     if len(potential_cells) > 15:
    #         # Combine all points from all cells
    #         all_points = np.concatenate(potential_cells)
            
    #         # Find the Convex Hull (the rubber band around all cells)
    #         hull = cv2.convexHull(all_points)
            
    #         # Approximate the hull to a 4-sided polygon (The Grid)
    #         peri = cv2.arcLength(hull, True)
    #         grid_contour = cv2.approxPolyDP(hull, 0.02 * peri, True)
            
    #         if len(grid_contour) == 4:
    #             # Reshape to (4, 2) and add offsets back
    #             corners = grid_contour.reshape(4, 2).astype(np.float32)
    #             corners[:, 0] += x_off
    #             corners[:, 1] += y_off
                
    #             # Sort corners (top-left, top-right, bottom-right, bottom-left)
    #             return self._order_corners(corners)
                
    #     return None

    # def find_sudoku_grid(self) -> np.ndarray:
    #     """
    #     Main detection pipeline.
    #     STRATEGY: Try Blob Detection first (handles perspective/trapezoids best).
    #     Fallback to Line Detection if blobs fail.
    #     """
    #     print("=" * 70)
    #     print("HYBRID REFINED SUDOKU DETECTOR")
    #     print("=" * 70)
        
    #     # Stage 1: Get the general area
    #     print("\nSTAGE 1: Find Grid Region")
    #     self.coarse_region = self._find_grid_region()
        
    #     # Stage 2: Try Blob/Contour Detection
    #     print("\nSTAGE 2: Attempting Blob/Cell Detection (Strategy A)")
    #     blob_corners = self._find_grid_via_blobs()
        
    #     if blob_corners is not None:
    #         print("✓ Blob detection SUCCESS! Grid found via cells.")
    #         self.grid_corners = blob_corners
    #         self.grid_rotation = 0.0 # Perspective transform handles rotation implicitly
    #         return self.grid_corners
            
    #     # Fallback: Line Detection
    #     print("\n⚠ Blob detection failed. Switching to Line Strategy (Strategy B).")
    #     print("\nSTAGE 2B: Line/Divider Detection")
    #     self.grid_rotation = self._detect_rotation()
    #     self._find_and_refine_dividers() 
        
    #     print("\nSTAGE 3: Calculate Grid Corners from Lines")
    #     self.grid_corners = self._calculate_corners()
        
    #     return self.grid_corners


    # def _find_grid_via_blobs(self) -> Optional[np.ndarray]:
    #     """
    #     STRATEGY A: BLOB DETECTION
    #     Finds the white squares (cells) and wraps a boundary around them.
    #     """
    #     # 1. Get Region of Interest (ROI)
    #     x_off, y_off = self.coarse_region['x'], self.coarse_region['y']
    #     w, h = self.coarse_region['width'], self.coarse_region['height']
    #     roi = self.gray[y_off:y_off+h, x_off:x_off+w]
        
    #     # 2. Preprocessing specifically for blobs
    #     # Gaussian Blur reduces noise (texture of the paper/screen)
    #     blur = cv2.GaussianBlur(roi, (5, 5), 0)
        
    #     # Adaptive Threshold: INVERSE so background is black, cells are white
    #     thresh = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
    #                                   cv2.THRESH_BINARY_INV, 11, 2)
        
    #     # 3. Find Contours (The white blobs)
    #     contours, _ = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        
    #     # 4. Filter for "Cell-like" blobs
    #     potential_cells = []
    #     # A cell should be roughly 1/81th of the area, but we allow variation
    #     min_area = (w * h) / (81 * 4) 
    #     max_area = (w * h) / 9        
        
    #     for cnt in contours:
    #         area = cv2.contourArea(cnt)
    #         if area < min_area or area > max_area:
    #             continue
            
    #         # Check shape: A cell is roughly a square/quadrilateral
    #         peri = cv2.arcLength(cnt, True)
    #         approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
            
    #         # We accept 4 corners (perfect) up to 6 (slightly noisy corners)
    #         if 4 <= len(approx) <= 6:
    #             potential_cells.append(approx)

    #     print(f"  Found {len(potential_cells)} potential cell blobs")

    #     # 5. Construct Grid from Blobs
    #     # If we found enough cells (e.g., >15 out of 81), we can trust this method
    #     if len(potential_cells) > 15:
    #         # Combine all points from all found cells into one big pile
    #         all_points = np.concatenate(potential_cells)
            
    #         # Find the "Convex Hull" (The rubber band that wraps around ALL points)
    #         hull = cv2.convexHull(all_points)
            
    #         # Approximate that hull into a 4-corner shape (The Grid)
    #         peri = cv2.arcLength(hull, True)
    #         grid_contour = cv2.approxPolyDP(hull, 0.02 * peri, True)
            
    #         if len(grid_contour) == 4:
    #             # We found exactly 4 corners!
    #             corners = grid_contour.reshape(4, 2).astype(np.float32)
                
    #             # Add the offset back to get global coordinates
    #             corners[:, 0] += x_off
    #             corners[:, 1] += y_off
                
    #             return self._order_corners(corners)
                
    #     return None

    def find_sudoku_grid(self) -> np.ndarray:
        """
        FINAL ROBUST PIPELINE:
        1. Find Coarse Region.
        2. STRATEGY A: Inner Grid Extrapolation (Priority).
        3. STRATEGY B: Fusion Blobs (Backup).
        """
        print("=" * 70)
        print("HYBRID SUDOKU DETECTOR v3 (Extrapolation Priority)")
        print("=" * 70)
        
        # --- STAGE 1: Coarse Region ---
        print("\nSTAGE 1: Find Grid Region")
        self.coarse_region = self._find_grid_region()
        
        # --- STAGE 2: Extrapolation (Math-based, ignores faint borders) ---
        print("\nSTAGE 2: Attempting Inner Extrapolation (Strategy A)")
        extrapolated_corners = self._find_grid_via_extrapolation()
        
        if extrapolated_corners is not None:
             print("✓ Extrapolation SUCCESS! Calculated grid from inner lines.")
             self.grid_corners = extrapolated_corners
             return self.grid_corners

        # --- STAGE 3: Fusion Blobs (Appearance-based) ---
        print("\n⚠ Extrapolation failed. Switching to Fusion Blobs (Strategy B).")
        blob_corners = self._find_grid_via_blobs()
        
        if blob_corners is not None:
            print("✓ Blob detection SUCCESS! Found fused grid.")
            self.grid_corners = blob_corners
            return self.grid_corners

        # --- FINAL FALLBACK ---
        print("❌ All strategies failed. Returning coarse region.")
        x, y = self.coarse_region['x'], self.coarse_region['y']
        w, h = self.coarse_region['width'], self.coarse_region['height']
        self.grid_corners = np.array([[x, y], [x+w, y], [x+w, y+h], [x, y+h]], dtype=np.float32)
        return self.grid_corners

    # def _find_grid_via_extrapolation(self) -> Optional[np.ndarray]:
    #     """
    #     STRATEGY B: ROTATION-CORRECTED EXTRAPOLATION (WITH DEBUG VISUALIZATION)
    #     1. Auto-rotate ROI to be upright using Projection Maximization.
    #     2. Find inner # lines.
    #     3. EXPORT DEBUG IMAGE showing exactly which lines were picked.
    #     4. Extrapolate corners.
    #     """
    #     # Ensure debug directory exists
    #     os.makedirs("ocr-debug-cells", exist_ok=True)
        
    #     # 1. Get ROI
    #     x_off, y_off = self.coarse_region['x'], self.coarse_region['y']
    #     w, h = self.coarse_region['width'], self.coarse_region['height']
    #     roi = self.gray[y_off:y_off+h, x_off:x_off+w]
        
    #     # --- STEP 1: Find Best Rotation (Projection Maximization) ---
    #     best_angle = 0.0
    #     max_contrast = 0
        
    #     # Downscale for speed
    #     small_roi = cv2.resize(roi, (0,0), fx=0.5, fy=0.5)
    #     blur = cv2.GaussianBlur(small_roi, (5, 5), 0)
    #     thresh = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
    #                                   cv2.THRESH_BINARY_INV, 11, 2)
        
    #     # Scan angles -12 to +12
    #     for angle in range(-12, 13, 1):
    #         h_s, w_s = thresh.shape
    #         center = (w_s // 2, h_s // 2)
    #         M = cv2.getRotationMatrix2D(center, angle, 1.0)
    #         rotated = cv2.warpAffine(thresh, M, (w_s, h_s))
            
    #         row_sums = np.sum(rotated, axis=1)
    #         col_sums = np.sum(rotated, axis=0)
    #         score = np.var(row_sums) + np.var(col_sums)
            
    #         if score > max_contrast:
    #             max_contrast = score
    #             best_angle = angle
        
    #     print(f"  ✓ Found alignment angle: {best_angle}°")
    #     self.grid_rotation = best_angle

    #     # --- STEP 2: Rotate Upright ---
    #     center = (w // 2, h // 2)
    #     M = cv2.getRotationMatrix2D(center, best_angle, 1.0)
    #     roi_upright = cv2.warpAffine(roi, M, (w, h))
        
    #     # Create DEBUG image (color)
    #     debug_vis = cv2.cvtColor(roi_upright, cv2.COLOR_GRAY2BGR)
        
    #     # --- STEP 3: Find Lines ---
    #     blur = cv2.GaussianBlur(roi_upright, (7, 7), 0)
    #     thresh = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
    #                                   cv2.THRESH_BINARY_INV, 11, 2)
        
    #     # Morphological open to isolate lines
    #     h_lines_img = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, np.ones((1, w//3), np.uint8))
    #     v_lines_img = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, np.ones((h//3, 1), np.uint8))
        
    #     h_sums = np.sum(h_lines_img, axis=1)
    #     v_sums = np.sum(v_lines_img, axis=0)
        
    #     # Peak finding
    #     def find_peaks(data, min_dist, threshold):
    #         peaks = []
    #         for i in range(1, len(data)-1):
    #             if data[i] > threshold and data[i] > data[i-1] and data[i] > data[i+1]:
    #                 if not peaks or (i - peaks[-1] > min_dist):
    #                     peaks.append(i)
    #                 elif data[i] > data[peaks[-1]]:
    #                     peaks[-1] = i
    #         return peaks

    #     h_peaks = find_peaks(h_sums, min_dist=h//12, threshold=np.max(h_sums)*0.2)
    #     v_peaks = find_peaks(v_sums, min_dist=w//12, threshold=np.max(v_sums)*0.2)
        
    #     # Draw ALL candidates in faint gray for debugging
    #     for p in h_peaks: cv2.line(debug_vis, (0, p), (w, p), (50, 50, 50), 1)
    #     for p in v_peaks: cv2.line(debug_vis, (p, 0), (p, h), (50, 50, 50), 1)

    #     # --- STEP 4: Select Inner Pair ---
    #     def select_inner_pair(peaks, size):
    #         if len(peaks) < 2: return None
    #         best_pair = None
    #         min_score = float('inf')
    #         target1, target2 = size * 0.33, size * 0.66
            
    #         for i in range(len(peaks)):
    #             for j in range(i+1, len(peaks)):
    #                 p1, p2 = peaks[i], peaks[j]
    #                 score = (abs(p1 - target1) + abs(p2 - target2))
    #                 dist = abs(p2 - p1)
    #                 # Relaxed tolerance: 25% to 45% of screen
    #                 if size * 0.25 < dist < size * 0.45:
    #                     if score < min_score:
    #                         min_score = score
    #                         best_pair = (p1, p2)
    #         return best_pair

    #     inner_h = select_inner_pair(h_peaks, h)
    #     inner_v = select_inner_pair(v_peaks, w)
        
    #     if not inner_h or not inner_v:
    #         print("  Failed to find inner grid structure.")
    #         cv2.imwrite("ocr-debug-cells/debug_gray_gride_inline_selection_FAILED.jpg", debug_vis)
    #         return None 
            
    #     # DRAW SELECTED INNER LINES (CYAN)
    #     cv2.line(debug_vis, (0, inner_h[0]), (w, inner_h[0]), (255, 255, 0), 2)
    #     cv2.line(debug_vis, (0, inner_h[1]), (w, inner_h[1]), (255, 255, 0), 2)
    #     cv2.line(debug_vis, (inner_v[0], 0), (inner_v[0], h), (255, 255, 0), 2)
    #     cv2.line(debug_vis, (inner_v[1], 0), (inner_v[1], h), (255, 255, 0), 2)

    #     # --- STEP 5: Extrapolate Outer Box ---
    #     center_h_dist = (inner_h[1] - inner_h[0]) 
    #     center_v_dist = (inner_v[1] - inner_v[0])
        
    #     top_y = inner_h[0] - center_h_dist
    #     bottom_y = inner_h[1] + center_h_dist
    #     left_x = inner_v[0] - center_v_dist
    #     right_x = inner_v[1] + center_v_dist
        
    #     # PADDING (25% for floating numbers)
    #     pad_x = center_v_dist * 0.25 
    #     pad_y = center_h_dist * 0.25
        
    #     box = np.array([
    #         [left_x - pad_x, top_y - pad_y],    # TL
    #         [right_x + pad_x, top_y - pad_y],   # TR
    #         [right_x + pad_x, bottom_y + pad_y],# BR
    #         [left_x - pad_x, bottom_y + pad_y]  # BL
    #     ], dtype=np.float32)

    #     # DRAW CALCULATED OUTER BOX (YELLOW)
    #     for i in range(4):
    #         pt1 = (int(box[i][0]), int(box[i][1]))
    #         pt2 = (int(box[(i+1)%4][0]), int(box[(i+1)%4][1]))
    #         cv2.line(debug_vis, pt1, pt2, (0, 255, 255), 3)

    #     # SAVE DEBUG IMAGE
    #     cv2.imwrite("ocr-debug-cells/debug_gray_gride_inline_selection.jpg", debug_vis)
    #     print("  ✓ Saved debug selection to 'ocr-debug-cells/debug_gray_gride_inline_selection.jpg'")

    #     # --- STEP 6: Un-Rotate ---
    #     ones = np.ones(shape=(len(box), 1))
    #     points_ones = np.hstack([box, ones])
        
    #     M_inv = cv2.invertAffineTransform(M)
    #     original_points = M_inv.dot(points_ones.T).T
        
    #     # Add offsets
    #     original_points[:, 0] += x_off
    #     original_points[:, 1] += y_off
        
    #     return original_points.astype(np.float32)
    
    # def _find_grid_via_extrapolation(self) -> Optional[np.ndarray]:
    #     """
    #     STRATEGY B: PRECISION EXTRAPOLATION
    #     1. Fine-tune rotation (0.1 degree precision).
    #     2. Find inner grid lines.
    #     3. Calculate outer boundary.
    #     4. CLIP inner lines to create the finite # shape.
    #     """
    #     os.makedirs("ocr-debug-cells", exist_ok=True)
        
    #     # 1. Get ROI
    #     x_off, y_off = self.coarse_region['x'], self.coarse_region['y']
    #     w, h = self.coarse_region['width'], self.coarse_region['height']
    #     roi = self.gray[y_off:y_off+h, x_off:x_off+w]
        
    #     # --- STEP 1: Rotation (Two-Pass for Precision) ---
    #     # Pass 1: Coarse Search (-10 to 10, step 1)
    #     best_angle = 0.0
    #     max_contrast = 0
        
    #     small_roi = cv2.resize(roi, (0,0), fx=0.5, fy=0.5)
    #     blur = cv2.GaussianBlur(small_roi, (5, 5), 0)
    #     thresh = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
    #                                   cv2.THRESH_BINARY_INV, 11, 2)
        
    #     for angle in range(-10, 11, 1):
    #         M = cv2.getRotationMatrix2D((thresh.shape[1]//2, thresh.shape[0]//2), angle, 1.0)
    #         rotated = cv2.warpAffine(thresh, M, (thresh.shape[1], thresh.shape[0]))
    #         score = np.var(np.sum(rotated, axis=1)) + np.var(np.sum(rotated, axis=0))
    #         if score > max_contrast:
    #             max_contrast = score
    #             best_angle = angle
                
    #     # Pass 2: Fine Tuning (step 0.1) around the best coarse angle
    #     # This fixes the "slightly off" horizontal line
    #     coarse_angle = best_angle
    #     max_contrast = 0 # Reset
        
    #     print(f"  Coarse angle: {coarse_angle}°. Fine-tuning...")
        
    #     for offset in np.arange(-1.5, 1.6, 0.1):
    #         angle = coarse_angle + offset
    #         M = cv2.getRotationMatrix2D((thresh.shape[1]//2, thresh.shape[0]//2), angle, 1.0)
    #         rotated = cv2.warpAffine(thresh, M, (thresh.shape[1], thresh.shape[0]))
    #         score = np.var(np.sum(rotated, axis=1)) + np.var(np.sum(rotated, axis=0))
    #         if score > max_contrast:
    #             max_contrast = score
    #             best_angle = angle
                
    #     print(f"  ✓ Precise alignment angle: {best_angle:.1f}°")
    #     self.grid_rotation = best_angle

    #     # --- STEP 2: Rotate Upright ---
    #     center = (w // 2, h // 2)
    #     M = cv2.getRotationMatrix2D(center, best_angle, 1.0)
    #     roi_upright = cv2.warpAffine(roi, M, (w, h))
    #     debug_vis = cv2.cvtColor(roi_upright, cv2.COLOR_GRAY2BGR) # For drawing

    #     # --- STEP 3: Find Lines (Same logic, better data) ---
    #     blur = cv2.GaussianBlur(roi_upright, (7, 7), 0)
    #     thresh = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
    #                                   cv2.THRESH_BINARY_INV, 11, 2)
        
    #     h_lines_img = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, np.ones((1, w//3), np.uint8))
    #     v_lines_img = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, np.ones((h//3, 1), np.uint8))
        
    #     h_sums = np.sum(h_lines_img, axis=1)
    #     v_sums = np.sum(v_lines_img, axis=0)
        
    #     # Peak finding
    #     def find_peaks(data, min_dist, threshold):
    #         peaks = []
    #         for i in range(1, len(data)-1):
    #             if data[i] > threshold and data[i] > data[i-1] and data[i] > data[i+1]:
    #                 if not peaks or (i - peaks[-1] > min_dist):
    #                     peaks.append(i)
    #                 elif data[i] > data[peaks[-1]]:
    #                     peaks[-1] = i
    #         return peaks

    #     h_peaks = find_peaks(h_sums, min_dist=h//12, threshold=np.max(h_sums)*0.2)
    #     v_peaks = find_peaks(v_sums, min_dist=w//12, threshold=np.max(v_sums)*0.2)
        
    #     # Select Inner Pair
    #     def select_inner_pair(peaks, size):
    #         if len(peaks) < 2: return None
    #         best_pair = None
    #         min_score = float('inf')
    #         target1, target2 = size * 0.33, size * 0.66
    #         for i in range(len(peaks)):
    #             for j in range(i+1, len(peaks)):
    #                 p1, p2 = peaks[i], peaks[j]
    #                 score = (abs(p1 - target1) + abs(p2 - target2))
    #                 dist = abs(p2 - p1)
    #                 if size * 0.25 < dist < size * 0.45:
    #                     if score < min_score:
    #                         min_score = score
    #                         best_pair = (p1, p2)
    #         return best_pair

    #     inner_h = select_inner_pair(h_peaks, h)
    #     inner_v = select_inner_pair(v_peaks, w)
        
    #     if not inner_h or not inner_v:
    #         print("  Failed to find inner grid structure.")
    #         cv2.imwrite("ocr-debug-cells/debug_gray_gride_inline_selection_FAILED.jpg", debug_vis)
    #         return None 

    #     # --- STEP 4: Extrapolate Bounds (Calculate the Box FIRST) ---
    #     center_h_dist = (inner_h[1] - inner_h[0]) 
    #     center_v_dist = (inner_v[1] - inner_v[0])
        
    #     top_y = inner_h[0] - center_h_dist
    #     bottom_y = inner_h[1] + center_h_dist
    #     left_x = inner_v[0] - center_v_dist
    #     right_x = inner_v[1] + center_v_dist
        
    #     # Safety Padding (25%)
    #     pad_x = center_v_dist * 0.25 
    #     pad_y = center_h_dist * 0.25
        
    #     # Define the exact bounds
    #     min_x_vis = int(left_x - pad_x)
    #     max_x_vis = int(right_x + pad_x)
    #     min_y_vis = int(top_y - pad_y)
    #     max_y_vis = int(bottom_y + pad_y)

    #     # --- STEP 5: Draw FINITE Segments (The # Shape) ---
    #     # 1. Draw Vertical Inner Lines (clipped to Top/Bottom)
    #     cv2.line(debug_vis, (inner_v[0], min_y_vis), (inner_v[0], max_y_vis), (255, 255, 0), 3)
    #     cv2.line(debug_vis, (inner_v[1], min_y_vis), (inner_v[1], max_y_vis), (255, 255, 0), 3)
        
    #     # 2. Draw Horizontal Inner Lines (clipped to Left/Right)
    #     cv2.line(debug_vis, (min_x_vis, inner_h[0]), (max_x_vis, inner_h[0]), (255, 255, 0), 3)
    #     cv2.line(debug_vis, (min_x_vis, inner_h[1]), (max_x_vis, inner_h[1]), (255, 255, 0), 3)

    #     # 3. Draw The Outer Box (Yellow)
    #     cv2.rectangle(debug_vis, (min_x_vis, min_y_vis), (max_x_vis, max_y_vis), (0, 255, 255), 2)
        
    #     # Save Debug Image
    #     cv2.imwrite("ocr-debug-cells/debug_gray_gride_inline_selection.jpg", debug_vis)
    #     print("  ✓ Saved finite segments to 'debug_gray_gride_inline_selection.jpg'")

    #     # --- STEP 6: Return Real Coordinates ---
    #     box = np.array([
    #         [left_x - pad_x, top_y - pad_y],    # TL
    #         [right_x + pad_x, top_y - pad_y],   # TR
    #         [right_x + pad_x, bottom_y + pad_y],# BR
    #         [left_x - pad_x, bottom_y + pad_y]  # BL
    #     ], dtype=np.float32)
        
    #     ones = np.ones(shape=(len(box), 1))
    #     points_ones = np.hstack([box, ones])
        
    #     M_inv = cv2.invertAffineTransform(M)
    #     original_points = M_inv.dot(points_ones.T).T
        
    #     original_points[:, 0] += x_off
    #     original_points[:, 1] += y_off
        
    #     return original_points.astype(np.float32)
    
    # def _find_grid_via_extrapolation(self) -> Optional[np.ndarray]:
    #     """
    #     STRATEGY B: PRECISION EXTRAPOLATION (WITH GAP BRIDGING)
    #     1. Fine-tune rotation.
    #     2. BRIDGE GAPS in lines using morphology so they are solid.
    #     3. Force-find inner grid lines (with fallback).
    #     4. Calculate outer boundary and clip lines.
    #     """
    #     os.makedirs("ocr-debug-cells", exist_ok=True)
        
    #     # 1. Get ROI
    #     x_off, y_off = self.coarse_region['x'], self.coarse_region['y']
    #     w, h = self.coarse_region['width'], self.coarse_region['height']
    #     roi = self.gray[y_off:y_off+h, x_off:x_off+w]
        
    #     # --- STEP 1: Rotation (Coarse + Fine) ---
    #     best_angle = 0.0
    #     max_contrast = 0
        
    #     # Downscale for speed
    #     small_roi = cv2.resize(roi, (0,0), fx=0.5, fy=0.5)
    #     blur = cv2.GaussianBlur(small_roi, (5, 5), 0)
    #     thresh = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
    #                                   cv2.THRESH_BINARY_INV, 11, 2)
        
    #     # Coarse Scan
    #     for angle in range(-12, 13, 1):
    #         M = cv2.getRotationMatrix2D((thresh.shape[1]//2, thresh.shape[0]//2), angle, 1.0)
    #         rotated = cv2.warpAffine(thresh, M, (thresh.shape[1], thresh.shape[0]))
    #         score = np.var(np.sum(rotated, axis=1)) + np.var(np.sum(rotated, axis=0))
    #         if score > max_contrast:
    #             max_contrast = score
    #             best_angle = angle
        
    #     # Fine Scan (critical for horizontal alignment)
    #     coarse_angle = best_angle
    #     for offset in np.arange(-1.5, 1.6, 0.1):
    #         angle = coarse_angle + offset
    #         M = cv2.getRotationMatrix2D((thresh.shape[1]//2, thresh.shape[0]//2), angle, 1.0)
    #         rotated = cv2.warpAffine(thresh, M, (thresh.shape[1], thresh.shape[0]))
    #         score = np.var(np.sum(rotated, axis=1)) + np.var(np.sum(rotated, axis=0))
    #         if score > max_contrast:
    #             max_contrast = score
    #             best_angle = angle
                
    #     print(f"  ✓ Precise alignment angle: {best_angle:.1f}°")
    #     self.grid_rotation = best_angle

    #     # --- STEP 2: Rotate Upright ---
    #     center = (w // 2, h // 2)
    #     M = cv2.getRotationMatrix2D(center, best_angle, 1.0)
    #     roi_upright = cv2.warpAffine(roi, M, (w, h))
    #     debug_vis = cv2.cvtColor(roi_upright, cv2.COLOR_GRAY2BGR)

    #     # --- STEP 3: Solid Line Reconstruction (THE FIX) ---
    #     # 1. Invert and Threshold
    #     blur = cv2.GaussianBlur(roi_upright, (3, 3), 0)
    #     thresh = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_MEAN_C, 
    #                                   cv2.THRESH_BINARY_INV, 15, 5)
        
    #     # 2. Horizontal Morph (Make horizontal lines solid)
    #     h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (w//10, 1))
    #     h_lines_img = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, h_kernel)
        
    #     # 3. Vertical Morph (Make vertical lines solid)
    #     v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, h//10))
    #     v_lines_img = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, v_kernel)
        
    #     h_sums = np.sum(h_lines_img, axis=1)
    #     v_sums = np.sum(v_lines_img, axis=0)
        
    #     # --- STEP 4: Robust Selection ---
    #     def find_peaks(data, min_dist):
    #         # Find peaks that are significantly higher than the median noise
    #         threshold = np.mean(data) * 1.5 
    #         peaks = []
    #         for i in range(1, len(data)-1):
    #             if data[i] > threshold and data[i] > data[i-1] and data[i] > data[i+1]:
    #                 if not peaks or (i - peaks[-1] > min_dist):
    #                     peaks.append(i)
    #                 elif data[i] > data[peaks[-1]]: # Keep stronger
    #                     peaks[-1] = i
    #         return peaks

    #     h_peaks = find_peaks(h_sums, min_dist=h//10)
    #     v_peaks = find_peaks(v_sums, min_dist=w//10)
        
    #     # Fallback Selection Strategy
    #     def get_best_lines(peaks, size, orientation_name):
    #         # 1. Filter peaks to only keep those in the center 20%-80%
    #         center_peaks = [p for p in peaks if size*0.2 < p < size*0.8]
            
    #         # 2. If we have exactly 2, great.
    #         if len(center_peaks) == 2:
    #             return sorted(center_peaks)
            
    #         # 3. If we have more, try to find the pair closest to 1/3 and 2/3
    #         if len(center_peaks) > 2:
    #             best_pair = None
    #             min_score = float('inf')
    #             t1, t2 = size*0.33, size*0.66
    #             for i in range(len(center_peaks)):
    #                 for j in range(i+1, len(center_peaks)):
    #                     p1, p2 = center_peaks[i], center_peaks[j]
    #                     score = abs(p1-t1) + abs(p2-t2)
    #                     if score < min_score:
    #                         min_score = score
    #                         best_pair = (p1, p2)
    #             return sorted(best_pair)

    #         # 4. EMERGENCY FALLBACK: Just pick the two strongest lines in range
    #         # (We assume the peaks list is sorted by position, so we need strength)
    #         # Since we don't have strength map here easily, we fallback to geometry
    #         print(f"  ⚠ Strict selection failed for {orientation_name}. Using geometric guess.")
    #         return [int(size*0.33), int(size*0.66)]

    #     inner_h = get_best_lines(h_peaks, h, "Horizontal")
    #     inner_v = get_best_lines(v_peaks, w, "Vertical")

    #     # --- STEP 5: Extrapolate & Clip ---
    #     center_h_dist = (inner_h[1] - inner_h[0]) 
    #     center_v_dist = (inner_v[1] - inner_v[0])
        
    #     top_y = inner_h[0] - center_h_dist
    #     bottom_y = inner_h[1] + center_h_dist
    #     left_x = inner_v[0] - center_v_dist
    #     right_x = inner_v[1] + center_v_dist
        
    #     # Padding (25%)
    #     pad_x = center_v_dist * 0.25 
    #     pad_y = center_h_dist * 0.25
        
    #     min_x_vis = int(left_x - pad_x)
    #     max_x_vis = int(right_x + pad_x)
    #     min_y_vis = int(top_y - pad_y)
    #     max_y_vis = int(bottom_y + pad_y)

    #     # --- DRAW DEBUG (Finite Segments) ---
    #     # Vertical Inner (Clipped)
    #     cv2.line(debug_vis, (inner_v[0], min_y_vis), (inner_v[0], max_y_vis), (255, 255, 0), 4)
    #     cv2.line(debug_vis, (inner_v[1], min_y_vis), (inner_v[1], max_y_vis), (255, 255, 0), 4)
    #     # Horizontal Inner (Clipped)
    #     cv2.line(debug_vis, (min_x_vis, inner_h[0]), (max_x_vis, inner_h[0]), (255, 255, 0), 4)
    #     cv2.line(debug_vis, (min_x_vis, inner_h[1]), (max_x_vis, inner_h[1]), (255, 255, 0), 4)
    #     # Outer Box
    #     cv2.rectangle(debug_vis, (min_x_vis, min_y_vis), (max_x_vis, max_y_vis), (0, 255, 255), 2)
        
    #     cv2.imwrite("ocr-debug-cells/debug_gray_gride_inline_selection.jpg", debug_vis)
    #     print("  ✓ Saved debug selection")

    #     # --- STEP 6: Un-Rotate ---
    #     box = np.array([
    #         [left_x - pad_x, top_y - pad_y],    # TL
    #         [right_x + pad_x, top_y - pad_y],   # TR
    #         [right_x + pad_x, bottom_y + pad_y],# BR
    #         [left_x - pad_x, bottom_y + pad_y]  # BL
    #     ], dtype=np.float32)
        
    #     ones = np.ones(shape=(len(box), 1))
    #     points_ones = np.hstack([box, ones])
        
    #     M_inv = cv2.invertAffineTransform(M)
    #     original_points = M_inv.dot(points_ones.T).T
        
    #     original_points[:, 0] += x_off
    #     original_points[:, 1] += y_off
        
    #     return original_points.astype(np.float32)

    # very good one
    # def _find_grid_via_extrapolation(self) -> Optional[np.ndarray]:
    #     """
    #     STRATEGY B: FORCED SPLIT-SEARCH EXTRAPOLATION
    #     1. Fine-tune rotation (proven to work).
    #     2. Use Sobel Edge Detection (cuts through glare).
    #     3. FORCE-FIND one line in the 33% zone and one in the 66% zone.
    #     4. Calculate outer boundary.
    #     """
    #     os.makedirs("ocr-debug-cells", exist_ok=True)
        
    #     # 1. Get ROI
    #     x_off, y_off = self.coarse_region['x'], self.coarse_region['y']
    #     w, h = self.coarse_region['width'], self.coarse_region['height']
    #     roi = self.gray[y_off:y_off+h, x_off:x_off+w]
        
    #     # --- STEP 1: Rotation (Keep your working logic) ---
    #     best_angle = 0.0
    #     max_contrast = 0
        
    #     # Downscale for speed
    #     small_roi = cv2.resize(roi, (0,0), fx=0.5, fy=0.5)
    #     blur = cv2.GaussianBlur(small_roi, (5, 5), 0)
    #     thresh = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
    #                                   cv2.THRESH_BINARY_INV, 11, 2)
        
    #     # Coarse Scan
    #     for angle in range(-12, 13, 1):
    #         M = cv2.getRotationMatrix2D((thresh.shape[1]//2, thresh.shape[0]//2), angle, 1.0)
    #         rotated = cv2.warpAffine(thresh, M, (thresh.shape[1], thresh.shape[0]))
    #         score = np.var(np.sum(rotated, axis=1)) + np.var(np.sum(rotated, axis=0))
    #         if score > max_contrast:
    #             max_contrast = score
    #             best_angle = angle
        
    #     # Fine Scan
    #     coarse_angle = best_angle
    #     for offset in np.arange(-1.5, 1.6, 0.1):
    #         angle = coarse_angle + offset
    #         M = cv2.getRotationMatrix2D((thresh.shape[1]//2, thresh.shape[0]//2), angle, 1.0)
    #         rotated = cv2.warpAffine(thresh, M, (thresh.shape[1], thresh.shape[0]))
    #         score = np.var(np.sum(rotated, axis=1)) + np.var(np.sum(rotated, axis=0))
    #         if score > max_contrast:
    #             max_contrast = score
    #             best_angle = angle
                
    #     self.grid_rotation = best_angle
        
    #     # Rotate Upright
    #     center = (w // 2, h // 2)
    #     M = cv2.getRotationMatrix2D(center, best_angle, 1.0)
    #     roi_upright = cv2.warpAffine(roi, M, (w, h))
    #     debug_vis = cv2.cvtColor(roi_upright, cv2.COLOR_GRAY2BGR)

    #     # --- STEP 2: SOBEL EDGE DETECTION (Better than Threshold) ---
    #     # Use gradients to find vertical and horizontal edges
    #     # dx=0, dy=1 -> Horizontal Edges
    #     sob_y = cv2.Sobel(roi_upright, cv2.CV_8U, 0, 1, ksize=3)
    #     # dx=1, dy=0 -> Vertical Edges
    #     sob_x = cv2.Sobel(roi_upright, cv2.CV_8U, 1, 0, ksize=3)
        
    #     # Sum them up to get 1D signals
    #     h_sums = np.sum(sob_y, axis=1) # Row sums (finds horizontal lines)
    #     v_sums = np.sum(sob_x, axis=0) # Col sums (finds vertical lines)

    #     # --- STEP 3: FORCED SPLIT-SEARCH (The Fix) ---
    #     def force_find_inner_pair(signal, length):
    #         # 1. Zero out the edges (First 20% and Last 20%)
    #         # This prevents finding the phone border
    #         mask = np.zeros_like(signal)
    #         start_safe = int(length * 0.20)
    #         end_safe = int(length * 0.80)
    #         mask[start_safe:end_safe] = 1
    #         signal = signal * mask
            
    #         # 2. Split into "Left Zone" (25-45%) and "Right Zone" (55-75%)
    #         # We assume the inner lines MUST be in these buckets
    #         mid = length // 2
            
    #         # Find max peak in the "First Third" zone
    #         zone1_start = int(length * 0.25)
    #         zone1_end = int(length * 0.45)
    #         # Slice safe check
    #         zone1_slice = signal[zone1_start:zone1_end]
    #         if len(zone1_slice) == 0: p1 = int(length * 0.33)
    #         else: p1 = zone1_start + np.argmax(zone1_slice)
            
    #         # Find max peak in the "Second Third" zone
    #         zone2_start = int(length * 0.55)
    #         zone2_end = int(length * 0.75)
    #         zone2_slice = signal[zone2_start:zone2_end]
    #         if len(zone2_slice) == 0: p2 = int(length * 0.66)
    #         else: p2 = zone2_start + np.argmax(zone2_slice)
            
    #         return sorted([p1, p2])

    #     inner_h = force_find_inner_pair(h_sums, h)
    #     inner_v = force_find_inner_pair(v_sums, w)

    #     # --- STEP 4: Extrapolate & Clip ---
    #     center_h_dist = (inner_h[1] - inner_h[0]) 
    #     center_v_dist = (inner_v[1] - inner_v[0])
        
    #     top_y = inner_h[0] - center_h_dist
    #     bottom_y = inner_h[1] + center_h_dist
    #     left_x = inner_v[0] - center_v_dist
    #     right_x = inner_v[1] + center_v_dist
        
    #     # PADDING (25%)
    #     pad_x = center_v_dist * 0.25 
    #     pad_y = center_h_dist * 0.25
        
    #     min_x_vis = int(left_x - pad_x)
    #     max_x_vis = int(right_x + pad_x)
    #     min_y_vis = int(top_y - pad_y)
    #     max_y_vis = int(bottom_y + pad_y)

    #     # --- DEBUG DRAWING (Finite Segments) ---
    #     # 1. Inner Verticals (Cyan)
    #     cv2.line(debug_vis, (inner_v[0], min_y_vis), (inner_v[0], max_y_vis), (255, 255, 0), 4)
    #     cv2.line(debug_vis, (inner_v[1], min_y_vis), (inner_v[1], max_y_vis), (255, 255, 0), 4)
    #     # 2. Inner Horizontals (Cyan)
    #     cv2.line(debug_vis, (min_x_vis, inner_h[0]), (max_x_vis, inner_h[0]), (255, 255, 0), 4)
    #     cv2.line(debug_vis, (min_x_vis, inner_h[1]), (max_x_vis, inner_h[1]), (255, 255, 0), 4)
    #     # 3. Outer Box (Yellow)
    #     cv2.rectangle(debug_vis, (min_x_vis, min_y_vis), (max_x_vis, max_y_vis), (0, 255, 255), 2)
        
    #     cv2.imwrite("ocr-debug-cells/debug_gray_gride_inline_selection.jpg", debug_vis)
    #     print("  ✓ Saved debug selection")

    #     # --- STEP 5: Un-Rotate ---
    #     box = np.array([
    #         [left_x - pad_x, top_y - pad_y],    # TL
    #         [right_x + pad_x, top_y - pad_y],   # TR
    #         [right_x + pad_x, bottom_y + pad_y],# BR
    #         [left_x - pad_x, bottom_y + pad_y]  # BL
    #     ], dtype=np.float32)
        
    #     ones = np.ones(shape=(len(box), 1))
    #     points_ones = np.hstack([box, ones])
        
    #     M_inv = cv2.invertAffineTransform(M)
    #     original_points = M_inv.dot(points_ones.T).T
        
    #     original_points[:, 0] += x_off
    #     original_points[:, 1] += y_off
        
    #     return original_points.astype(np.float32)
    
    # it' also working somewhat similar
    # def _find_grid_via_extrapolation(self) -> Optional[np.ndarray]:
    #     """
    #     STRATEGY B: PRECISION EXTRAPOLATION (FINITE SEGMENTS)
    #     1. Fine-tune rotation.
    #     2. Use Sobel/Top-Hat to find lines.
    #     3. Force-find inner grid lines.
    #     4. Calculate outer boundary and CLIP inner lines to it.
    #     5. EXPORT FINITE SEGMENTS for visualization.
    #     """
    #     os.makedirs("ocr-debug-cells", exist_ok=True)
        
    #     # 1. Get ROI
    #     x_off, y_off = self.coarse_region['x'], self.coarse_region['y']
    #     w, h = self.coarse_region['width'], self.coarse_region['height']
    #     roi = self.gray[y_off:y_off+h, x_off:x_off+w]
        
    #     # --- STEP 1: Rotation ---
    #     best_angle = 0.0
    #     max_contrast = 0
        
    #     small_roi = cv2.resize(roi, (0,0), fx=0.5, fy=0.5)
    #     blur = cv2.GaussianBlur(small_roi, (5, 5), 0)
    #     thresh = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
    #                                   cv2.THRESH_BINARY_INV, 11, 2)
        
    #     # Coarse Scan
    #     for angle in range(-12, 13, 1):
    #         M = cv2.getRotationMatrix2D((thresh.shape[1]//2, thresh.shape[0]//2), angle, 1.0)
    #         rotated = cv2.warpAffine(thresh, M, (thresh.shape[1], thresh.shape[0]))
    #         score = np.var(np.sum(rotated, axis=1)) + np.var(np.sum(rotated, axis=0))
    #         if score > max_contrast:
    #             max_contrast = score
    #             best_angle = angle
        
    #     # Fine Scan
    #     coarse_angle = best_angle
    #     for offset in np.arange(-1.5, 1.6, 0.1):
    #         angle = coarse_angle + offset
    #         M = cv2.getRotationMatrix2D((thresh.shape[1]//2, thresh.shape[0]//2), angle, 1.0)
    #         rotated = cv2.warpAffine(thresh, M, (thresh.shape[1], thresh.shape[0]))
    #         score = np.var(np.sum(rotated, axis=1)) + np.var(np.sum(rotated, axis=0))
    #         if score > max_contrast:
    #             max_contrast = score
    #             best_angle = angle
                
    #     self.grid_rotation = best_angle
        
    #     # Rotate Upright
    #     center = (w // 2, h // 2)
    #     M = cv2.getRotationMatrix2D(center, best_angle, 1.0)
    #     # We need M_inv later to map points back
    #     M_inv = cv2.invertAffineTransform(M)
    #     roi_upright = cv2.warpAffine(roi, M, (w, h))

    #     # --- STEP 2: Line Detection ---
    #     # Sobel is best for structure
    #     sob_y = cv2.Sobel(roi_upright, cv2.CV_8U, 0, 1, ksize=3)
    #     sob_x = cv2.Sobel(roi_upright, cv2.CV_8U, 1, 0, ksize=3)
    #     h_sums = np.sum(sob_y, axis=1)
    #     v_sums = np.sum(sob_x, axis=0)

    #     # --- STEP 3: Forced Split-Search ---
    #     def force_find_inner_pair(signal, length):
    #         mask = np.zeros_like(signal)
    #         start_safe = int(length * 0.20)
    #         end_safe = int(length * 0.80)
    #         mask[start_safe:end_safe] = 1
    #         signal = signal * mask
            
    #         zone1_start = int(length * 0.25)
    #         zone1_end = int(length * 0.45)
    #         zone1_slice = signal[zone1_start:zone1_end]
    #         if len(zone1_slice) == 0: p1 = int(length * 0.33)
    #         else: p1 = zone1_start + np.argmax(zone1_slice)
            
    #         zone2_start = int(length * 0.55)
    #         zone2_end = int(length * 0.75)
    #         zone2_slice = signal[zone2_start:zone2_end]
    #         if len(zone2_slice) == 0: p2 = int(length * 0.66)
    #         else: p2 = zone2_start + np.argmax(zone2_slice)
            
    #         return sorted([p1, p2])

    #     inner_h = force_find_inner_pair(h_sums, h)
    #     inner_v = force_find_inner_pair(v_sums, w)

    #     # --- STEP 4: Calculate Bounds ---
    #     center_h_dist = (inner_h[1] - inner_h[0]) 
    #     center_v_dist = (inner_v[1] - inner_v[0])
        
    #     top_y = inner_h[0] - center_h_dist
    #     bottom_y = inner_h[1] + center_h_dist
    #     left_x = inner_v[0] - center_v_dist
    #     right_x = inner_v[1] + center_v_dist
        
    #     # Padding (25%)
    #     pad_x = center_v_dist * 0.25 
    #     pad_y = center_h_dist * 0.25
        
    #     min_x_vis = int(left_x - pad_x)
    #     max_x_vis = int(right_x + pad_x)
    #     min_y_vis = int(top_y - pad_y)
    #     max_y_vis = int(bottom_y + pad_y)

    #     # --- STEP 5: EXPORT FINITE SEGMENTS (THE FIX) ---
    #     # We define the segments in "Upright" space
    #     # H1: (min_x, h1) -> (max_x, h1)
    #     # H2: (min_x, h2) -> (max_x, h2)
    #     # V1: (v1, min_y) -> (v1, max_y)
    #     # V2: (v2, min_y) -> (v2, max_y)
        
    #     upright_segments_h = [
    #         np.array([[[min_x_vis, inner_h[0]]], [[max_x_vis, inner_h[0]]]], dtype=np.float32),
    #         np.array([[[min_x_vis, inner_h[1]]], [[max_x_vis, inner_h[1]]]], dtype=np.float32)
    #     ]
    #     upright_segments_v = [
    #         np.array([[[inner_v[0], min_y_vis]], [[inner_v[0], max_y_vis]]], dtype=np.float32),
    #         np.array([[[inner_v[1], min_y_vis]], [[inner_v[1], max_y_vis]]], dtype=np.float32)
    #     ]

    #     # Helper to un-rotate a segment
    #     def unrotate_segment(pts):
    #         # pts is shape (2, 1, 2) -> Start and End points
    #         # transform takes (N, 1, 2)
    #         transformed = cv2.transform(pts, M_inv) 
    #         p1 = transformed[0][0]
    #         p2 = transformed[1][0]
    #         return (int(p1[0]), int(p1[1]), int(p2[0]), int(p2[1]))

    #     # Clear old dividers and populate with new FINITE segments
    #     self.h_dividers = []
    #     for seg in upright_segments_h:
    #         coords = unrotate_segment(seg)
    #         self.h_dividers.append({'segment': coords, 'thickness': 5}) # Dummy thickness
            
    #     self.v_dividers = []
    #     for seg in upright_segments_v:
    #         coords = unrotate_segment(seg)
    #         self.v_dividers.append({'segment': coords, 'thickness': 5})

    #     print(f"  ✓ Calculated {len(self.h_dividers)} finite horizontal segments")
    #     print(f"  ✓ Calculated {len(self.v_dividers)} finite vertical segments")

    #     # --- STEP 6: Return Outer Corners ---
    #     box = np.array([
    #         [left_x - pad_x, top_y - pad_y],    # TL
    #         [right_x + pad_x, top_y - pad_y],   # TR
    #         [right_x + pad_x, bottom_y + pad_y],# BR
    #         [left_x - pad_x, bottom_y + pad_y]  # BL
    #     ], dtype=np.float32)
        
    #     ones = np.ones(shape=(len(box), 1))
    #     points_ones = np.hstack([box, ones])
    #     original_points = M_inv.dot(points_ones.T).T
        
    #     original_points[:, 0] += x_off
    #     original_points[:, 1] += y_off
        
    #     return original_points.astype(np.float32)
    
    # def _find_grid_via_extrapolation(self) -> Optional[np.ndarray]:
    #     """
    #     STRATEGY B: PRECISION EXTRAPOLATION (WITH SEGMENT EXPORT)
    #     1. Fine-tune rotation.
    #     2. Use Sobel/Top-Hat to find lines.
    #     3. Force-find inner grid lines.
    #     4. Calculate outer boundary and CLIP inner lines to it.
    #     5. CRITICAL: Export these finite segments to self.h_dividers/v_dividers.
    #     """
    #     os.makedirs("ocr-debug-cells", exist_ok=True)
        
    #     # 1. Get ROI
    #     x_off, y_off = self.coarse_region['x'], self.coarse_region['y']
    #     w, h = self.coarse_region['width'], self.coarse_region['height']
    #     roi = self.gray[y_off:y_off+h, x_off:x_off+w]
        
    #     # --- STEP 1: Rotation ---
    #     best_angle = 0.0
    #     max_contrast = 0
        
    #     small_roi = cv2.resize(roi, (0,0), fx=0.5, fy=0.5)
    #     blur = cv2.GaussianBlur(small_roi, (5, 5), 0)
    #     thresh = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
    #                                   cv2.THRESH_BINARY_INV, 11, 2)
        
    #     # Coarse Scan
    #     for angle in range(-12, 13, 1):
    #         M = cv2.getRotationMatrix2D((thresh.shape[1]//2, thresh.shape[0]//2), angle, 1.0)
    #         rotated = cv2.warpAffine(thresh, M, (thresh.shape[1], thresh.shape[0]))
    #         score = np.var(np.sum(rotated, axis=1)) + np.var(np.sum(rotated, axis=0))
    #         if score > max_contrast:
    #             max_contrast = score
    #             best_angle = angle
        
    #     # Fine Scan
    #     coarse_angle = best_angle
    #     for offset in np.arange(-1.5, 1.6, 0.1):
    #         angle = coarse_angle + offset
    #         M = cv2.getRotationMatrix2D((thresh.shape[1]//2, thresh.shape[0]//2), angle, 1.0)
    #         rotated = cv2.warpAffine(thresh, M, (thresh.shape[1], thresh.shape[0]))
    #         score = np.var(np.sum(rotated, axis=1)) + np.var(np.sum(rotated, axis=0))
    #         if score > max_contrast:
    #             max_contrast = score
    #             best_angle = angle
                
    #     self.grid_rotation = best_angle
        
    #     # Rotate Upright
    #     center = (w // 2, h // 2)
    #     M = cv2.getRotationMatrix2D(center, best_angle, 1.0)
    #     # We need Inverse Matrix to map points back to original image
    #     M_inv = cv2.invertAffineTransform(M)
    #     roi_upright = cv2.warpAffine(roi, M, (w, h))

    #     # --- STEP 2: Line Detection ---
    #     sob_y = cv2.Sobel(roi_upright, cv2.CV_8U, 0, 1, ksize=3)
    #     sob_x = cv2.Sobel(roi_upright, cv2.CV_8U, 1, 0, ksize=3)
    #     h_sums = np.sum(sob_y, axis=1)
    #     v_sums = np.sum(sob_x, axis=0)

    #     # --- STEP 3: Forced Split-Search ---
    #     def force_find_inner_pair(signal, length):
    #         mask = np.zeros_like(signal)
    #         start_safe = int(length * 0.20)
    #         end_safe = int(length * 0.80)
    #         mask[start_safe:end_safe] = 1
    #         signal = signal * mask
            
    #         zone1_start = int(length * 0.25)
    #         zone1_end = int(length * 0.45)
    #         zone1_slice = signal[zone1_start:zone1_end]
    #         if len(zone1_slice) == 0: p1 = int(length * 0.33)
    #         else: p1 = zone1_start + np.argmax(zone1_slice)
            
    #         zone2_start = int(length * 0.55)
    #         zone2_end = int(length * 0.75)
    #         zone2_slice = signal[zone2_start:zone2_end]
    #         if len(zone2_slice) == 0: p2 = int(length * 0.66)
    #         else: p2 = zone2_start + np.argmax(zone2_slice)
            
    #         return sorted([p1, p2])

    #     inner_h = force_find_inner_pair(h_sums, h)
    #     inner_v = force_find_inner_pair(v_sums, w)

    #     # --- STEP 4: Calculate Bounds & Clip ---
    #     center_h_dist = (inner_h[1] - inner_h[0]) 
    #     center_v_dist = (inner_v[1] - inner_v[0])
        
    #     top_y = inner_h[0] - center_h_dist
    #     bottom_y = inner_h[1] + center_h_dist
    #     left_x = inner_v[0] - center_v_dist
    #     right_x = inner_v[1] + center_v_dist
        
    #     # Padding (25%)
    #     pad_x = center_v_dist * 0.25 
    #     pad_y = center_h_dist * 0.25
        
    #     min_x_vis = int(left_x - pad_x)
    #     max_x_vis = int(right_x + pad_x)
    #     min_y_vis = int(top_y - pad_y)
    #     max_y_vis = int(bottom_y + pad_y)

    #     # --- STEP 5: EXPORT FINITE SEGMENTS (THIS FIXES THE BLUE LINES) ---
    #     # 1. Define the lines in "Upright" space (Start -> End)
    #     # Horizontal lines go from Left Boundary to Right Boundary
    #     h_seg_1 = np.array([[[min_x_vis, inner_h[0]]], [[max_x_vis, inner_h[0]]]], dtype=np.float32)
    #     h_seg_2 = np.array([[[min_x_vis, inner_h[1]]], [[max_x_vis, inner_h[1]]]], dtype=np.float32)
        
    #     # Vertical lines go from Top Boundary to Bottom Boundary
    #     v_seg_1 = np.array([[[inner_v[0], min_y_vis]], [[inner_v[0], max_y_vis]]], dtype=np.float32)
    #     v_seg_2 = np.array([[[inner_v[1], min_y_vis]], [[inner_v[1], max_y_vis]]], dtype=np.float32)

    #     # 2. Helper to un-rotate a segment
    #     def unrotate_segment(pts):
    #         # Transform the start/end points back to original image rotation
    #         transformed = cv2.transform(pts, M_inv) 
    #         p1 = transformed[0][0]
    #         p2 = transformed[1][0]
    #         return (int(p1[0]), int(p1[1]), int(p2[0]), int(p2[1]))

    #     # 3. Save to class variables (so visualize_detection can draw them)
    #     self.h_dividers = []
    #     self.h_dividers.append({'segment': unrotate_segment(h_seg_1), 'thickness': 5})
    #     self.h_dividers.append({'segment': unrotate_segment(h_seg_2), 'thickness': 5})
            
    #     self.v_dividers = []
    #     self.v_dividers.append({'segment': unrotate_segment(v_seg_1), 'thickness': 5})
    #     self.v_dividers.append({'segment': unrotate_segment(v_seg_2), 'thickness': 5})

    #     print(f"  ✓ Exported finite segments: {len(self.h_dividers)}H, {len(self.v_dividers)}V")

    #     # --- STEP 6: Return Outer Corners ---
    #     box = np.array([
    #         [left_x - pad_x, top_y - pad_y],    # TL
    #         [right_x + pad_x, top_y - pad_y],   # TR
    #         [right_x + pad_x, bottom_y + pad_y],# BR
    #         [left_x - pad_x, bottom_y + pad_y]  # BL
    #     ], dtype=np.float32)
        
    #     ones = np.ones(shape=(len(box), 1))
    #     points_ones = np.hstack([box, ones])
    #     original_points = M_inv.dot(points_ones.T).T
        
    #     original_points[:, 0] += x_off
    #     original_points[:, 1] += y_off
        
    #     return original_points.astype(np.float32)

    # def _find_grid_via_extrapolation(self) -> Optional[np.ndarray]:
    #     """
    #     STRATEGY B: PRECISION EXTRAPOLATION (DECOUPLED VISUALIZATION)
    #     1. Fine-tune rotation.
    #     2. Force-find inner grid lines.
    #     3. Calculate TIGHT borders (for display lines).
    #     4. Calculate PADDED borders (for OCR box).
    #     5. EXPORT TIGHT SEGMENTS to self.h_dividers (This fixes the visual length).
    #     """
    #     os.makedirs("ocr-debug-cells", exist_ok=True)
        
    #     # 1. Get ROI
    #     x_off, y_off = self.coarse_region['x'], self.coarse_region['y']
    #     w, h = self.coarse_region['width'], self.coarse_region['height']
    #     roi = self.gray[y_off:y_off+h, x_off:x_off+w]
        
    #     # --- STEP 1: Rotation ---
    #     best_angle = 0.0
    #     max_contrast = 0
        
    #     small_roi = cv2.resize(roi, (0,0), fx=0.5, fy=0.5)
    #     blur = cv2.GaussianBlur(small_roi, (5, 5), 0)
    #     thresh = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
    #                                   cv2.THRESH_BINARY_INV, 11, 2)
        
    #     # Coarse Scan
    #     for angle in range(-12, 13, 1):
    #         M = cv2.getRotationMatrix2D((thresh.shape[1]//2, thresh.shape[0]//2), angle, 1.0)
    #         rotated = cv2.warpAffine(thresh, M, (thresh.shape[1], thresh.shape[0]))
    #         score = np.var(np.sum(rotated, axis=1)) + np.var(np.sum(rotated, axis=0))
    #         if score > max_contrast:
    #             max_contrast = score
    #             best_angle = angle
        
    #     # Fine Scan
    #     coarse_angle = best_angle
    #     for offset in np.arange(-1.5, 1.6, 0.1):
    #         angle = coarse_angle + offset
    #         M = cv2.getRotationMatrix2D((thresh.shape[1]//2, thresh.shape[0]//2), angle, 1.0)
    #         rotated = cv2.warpAffine(thresh, M, (thresh.shape[1], thresh.shape[0]))
    #         score = np.var(np.sum(rotated, axis=1)) + np.var(np.sum(rotated, axis=0))
    #         if score > max_contrast:
    #             max_contrast = score
    #             best_angle = angle
                
    #     self.grid_rotation = best_angle
        
    #     # Rotate Upright
    #     center = (w // 2, h // 2)
    #     M = cv2.getRotationMatrix2D(center, best_angle, 1.0)
    #     # We need Inverse Matrix to map points back to original image
    #     M_inv = cv2.invertAffineTransform(M)
    #     roi_upright = cv2.warpAffine(roi, M, (w, h))

    #     # --- STEP 2: Line Detection ---
    #     sob_y = cv2.Sobel(roi_upright, cv2.CV_8U, 0, 1, ksize=3)
    #     sob_x = cv2.Sobel(roi_upright, cv2.CV_8U, 1, 0, ksize=3)
    #     h_sums = np.sum(sob_y, axis=1)
    #     v_sums = np.sum(sob_x, axis=0)

    #     # --- STEP 3: Forced Split-Search ---
    #     def force_find_inner_pair(signal, length):
    #         mask = np.zeros_like(signal)
    #         start_safe = int(length * 0.20)
    #         end_safe = int(length * 0.80)
    #         mask[start_safe:end_safe] = 1
    #         signal = signal * mask
            
    #         zone1_start = int(length * 0.25)
    #         zone1_end = int(length * 0.45)
    #         zone1_slice = signal[zone1_start:zone1_end]
    #         if len(zone1_slice) == 0: p1 = int(length * 0.33)
    #         else: p1 = zone1_start + np.argmax(zone1_slice)
            
    #         zone2_start = int(length * 0.55)
    #         zone2_end = int(length * 0.75)
    #         zone2_slice = signal[zone2_start:zone2_end]
    #         if len(zone2_slice) == 0: p2 = int(length * 0.66)
    #         else: p2 = zone2_start + np.argmax(zone2_slice)
            
    #         return sorted([p1, p2])

    #     inner_h = force_find_inner_pair(h_sums, h)
    #     inner_v = force_find_inner_pair(v_sums, w)

    #     # --- STEP 4: Calculate Bounds ---
    #     center_h_dist = (inner_h[1] - inner_h[0]) 
    #     center_v_dist = (inner_v[1] - inner_v[0])
        
    #     # TIGHT BOUNDS (Exact Grid Ink) - Used for Blue/Red Lines
    #     tight_top = inner_h[0] - center_h_dist
    #     tight_bottom = inner_h[1] + center_h_dist
    #     tight_left = inner_v[0] - center_v_dist
    #     tight_right = inner_v[1] + center_v_dist

    #     # PADDED BOUNDS (For OCR Box) - Used for Green Box
    #     pad_x = center_v_dist * 0.25 
    #     pad_y = center_h_dist * 0.25
        
    #     padded_left = tight_left - pad_x
    #     padded_right = tight_right + pad_x
    #     padded_top = tight_top - pad_y
    #     padded_bottom = tight_bottom + pad_y

    #     # --- STEP 5: EXPORT TIGHT SEGMENTS (THIS IS THE FIX) ---
    #     # We explicitly create segments using the TIGHT coordinates, not the padded ones.
        
    #     # Horizontal Inner Lines (from tight_left to tight_right)
    #     h_seg_1 = np.array([[[tight_left, inner_h[0]]], [[tight_right, inner_h[0]]]], dtype=np.float32)
    #     h_seg_2 = np.array([[[tight_left, inner_h[1]]], [[tight_right, inner_h[1]]]], dtype=np.float32)
        
    #     # Vertical Inner Lines (from tight_top to tight_bottom)
    #     v_seg_1 = np.array([[[inner_v[0], tight_top]], [[inner_v[0], tight_bottom]]], dtype=np.float32)
    #     v_seg_2 = np.array([[[inner_v[1], tight_top]], [[inner_v[1], tight_bottom]]], dtype=np.float32)

    #     def unrotate_segment(pts):
    #         transformed = cv2.transform(pts, M_inv) 
    #         p1 = transformed[0][0]
    #         p2 = transformed[1][0]
    #         return (int(p1[0]), int(p1[1]), int(p2[0]), int(p2[1]))

    #     # We overwrite the class variables so the visualizer draws THESE lines
    #     self.h_dividers = []
    #     self.h_dividers.append({'segment': unrotate_segment(h_seg_1), 'thickness': 5})
    #     self.h_dividers.append({'segment': unrotate_segment(h_seg_2), 'thickness': 5})
            
    #     self.v_dividers = []
    #     self.v_dividers.append({'segment': unrotate_segment(v_seg_1), 'thickness': 5})
    #     self.v_dividers.append({'segment': unrotate_segment(v_seg_2), 'thickness': 5})
        
    #     print(f"  ✓ Exported TIGHT finite segments (ignoring padding)")

    #     # --- STEP 6: Return PADDED Outer Corners ---
    #     box = np.array([
    #         [padded_left, padded_top],      # TL
    #         [padded_right, padded_top],     # TR
    #         [padded_right, padded_bottom],  # BR
    #         [padded_left, padded_bottom]    # BL
    #     ], dtype=np.float32)
        
    #     ones = np.ones(shape=(len(box), 1))
    #     points_ones = np.hstack([box, ones])
    #     original_points = M_inv.dot(points_ones.T).T
        
    #     original_points[:, 0] += x_off
    #     original_points[:, 1] += y_off
        
    #     return original_points.astype(np.float32)

    def _find_grid_via_extrapolation(self) -> Optional[np.ndarray]:
        """
        STRATEGY B: PRECISION EXTRAPOLATION (TIGHT BOX FINALIZATION)
        1. Fine-tune rotation.
        2. Force-find inner grid lines.
        3. Calculate TIGHT borders (exact grid ink).
        4. Export TIGHT segments for Blue/Red lines.
        5. Return TIGHT box for Green selection (The # Shape).
        """
        os.makedirs("ocr-debug-cells", exist_ok=True)
        
        # 1. Get ROI
        x_off, y_off = self.coarse_region['x'], self.coarse_region['y']
        w, h = self.coarse_region['width'], self.coarse_region['height']
        roi = self.gray[y_off:y_off+h, x_off:x_off+w]
        
        # --- STEP 1: Rotation ---
        best_angle = 0.0
        max_contrast = 0
        
        small_roi = cv2.resize(roi, (0,0), fx=0.5, fy=0.5)
        blur = cv2.GaussianBlur(small_roi, (5, 5), 0)
        thresh = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                      cv2.THRESH_BINARY_INV, 11, 2)
        
        # Coarse Scan
        for angle in range(-12, 13, 1):
            M = cv2.getRotationMatrix2D((thresh.shape[1]//2, thresh.shape[0]//2), angle, 1.0)
            rotated = cv2.warpAffine(thresh, M, (thresh.shape[1], thresh.shape[0]))
            score = np.var(np.sum(rotated, axis=1)) + np.var(np.sum(rotated, axis=0))
            if score > max_contrast:
                max_contrast = score
                best_angle = angle
        
        # Fine Scan
        coarse_angle = best_angle
        for offset in np.arange(-1.5, 1.6, 0.1):
            angle = coarse_angle + offset
            M = cv2.getRotationMatrix2D((thresh.shape[1]//2, thresh.shape[0]//2), angle, 1.0)
            rotated = cv2.warpAffine(thresh, M, (thresh.shape[1], thresh.shape[0]))
            score = np.var(np.sum(rotated, axis=1)) + np.var(np.sum(rotated, axis=0))
            if score > max_contrast:
                max_contrast = score
                best_angle = angle
                
        self.grid_rotation = best_angle
        
        # Rotate Upright
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, best_angle, 1.0)
        M_inv = cv2.invertAffineTransform(M)
        roi_upright = cv2.warpAffine(roi, M, (w, h))

        # --- STEP 2: Line Detection ---
        sob_y = cv2.Sobel(roi_upright, cv2.CV_8U, 0, 1, ksize=3)
        sob_x = cv2.Sobel(roi_upright, cv2.CV_8U, 1, 0, ksize=3)
        h_sums = np.sum(sob_y, axis=1)
        v_sums = np.sum(sob_x, axis=0)

        # --- STEP 3: Forced Split-Search ---
        def force_find_inner_pair(signal, length):
            mask = np.zeros_like(signal)
            start_safe = int(length * 0.20)
            end_safe = int(length * 0.80)
            mask[start_safe:end_safe] = 1
            signal = signal * mask
            
            zone1_start = int(length * 0.25)
            zone1_end = int(length * 0.45)
            zone1_slice = signal[zone1_start:zone1_end]
            if len(zone1_slice) == 0: p1 = int(length * 0.33)
            else: p1 = zone1_start + np.argmax(zone1_slice)
            
            zone2_start = int(length * 0.55)
            zone2_end = int(length * 0.75)
            zone2_slice = signal[zone2_start:zone2_end]
            if len(zone2_slice) == 0: p2 = int(length * 0.66)
            else: p2 = zone2_start + np.argmax(zone2_slice)
            
            return sorted([p1, p2])

        inner_h = force_find_inner_pair(h_sums, h)
        inner_v = force_find_inner_pair(v_sums, w)

        # --- STEP 4: Calculate TIGHT Bounds (Exact # Shape) ---
        center_h_dist = (inner_h[1] - inner_h[0]) 
        center_v_dist = (inner_v[1] - inner_v[0])
        
        tight_top = inner_h[0] - center_h_dist
        tight_bottom = inner_h[1] + center_h_dist
        tight_left = inner_v[0] - center_v_dist
        tight_right = inner_v[1] + center_v_dist
        
        # --- STEP 5: EXPORT TIGHT SEGMENTS ---
        # Blue/Red Lines use EXACT TIGHT coordinates
        h_seg_1 = np.array([[[tight_left, inner_h[0]]], [[tight_right, inner_h[0]]]], dtype=np.float32)
        h_seg_2 = np.array([[[tight_left, inner_h[1]]], [[tight_right, inner_h[1]]]], dtype=np.float32)
        
        v_seg_1 = np.array([[[inner_v[0], tight_top]], [[inner_v[0], tight_bottom]]], dtype=np.float32)
        v_seg_2 = np.array([[[inner_v[1], tight_top]], [[inner_v[1], tight_bottom]]], dtype=np.float32)

        def unrotate_segment(pts):
            transformed = cv2.transform(pts, M_inv) 
            p1 = transformed[0][0]
            p2 = transformed[1][0]
            return (int(p1[0]), int(p1[1]), int(p2[0]), int(p2[1]))

        self.h_dividers = []
        self.h_dividers.append({'segment': unrotate_segment(h_seg_1), 'thickness': 5})
        self.h_dividers.append({'segment': unrotate_segment(h_seg_2), 'thickness': 5})
            
        self.v_dividers = []
        self.v_dividers.append({'segment': unrotate_segment(v_seg_1), 'thickness': 5})
        self.v_dividers.append({'segment': unrotate_segment(v_seg_2), 'thickness': 5})
        
        print(f"  ✓ Exported TIGHT finite segments")

        # --- STEP 6: Return PADDED Outer Corners (Safe for OCR) ---
        # We use a 15px buffer to ensure we capture the full outer numbers.
        # Don't worry if this looks "loose" - the Smart Slicer will fix it.
        pad = 6 
        
        box = np.array([
            [tight_left - pad, tight_top - pad],      # TL
            [tight_right + pad, tight_top - pad],     # TR
            [tight_right + pad, tight_bottom + pad],  # BR
            [tight_left - pad, tight_bottom + pad]    # BL
        ], dtype=np.float32)
        
        ones = np.ones(shape=(len(box), 1))
        points_ones = np.hstack([box, ones])
        original_points = M_inv.dot(points_ones.T).T
        
        original_points[:, 0] += x_off
        original_points[:, 1] += y_off
        
        return original_points.astype(np.float32)

    def _find_grid_via_blobs(self) -> Optional[np.ndarray]:
        """
        STRATEGY A: FUSION BLOB DETECTION
        Dilates the image to fuse all cells and numbers into one solid block,
        then finds the outline of that block.
        """
        # 1. Get Region of Interest
        x_off, y_off = self.coarse_region['x'], self.coarse_region['y']
        w, h = self.coarse_region['width'], self.coarse_region['height']
        roi = self.gray[y_off:y_off+h, x_off:x_off+w]
        
        # 2. Preprocess: High Contrast
        # Gaussian Blur to smooth out noise
        blur = cv2.GaussianBlur(roi, (7, 7), 0)
        
        # Adaptive Threshold (Inverse) -> Text and Lines become WHITE
        thresh = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                      cv2.THRESH_BINARY_INV, 11, 2)
        
        # 3. FUSION: Dilate to connect broken lines and floating numbers
        # This makes the "2" and "4" touch the main grid
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
        dilated = cv2.dilate(thresh, kernel, iterations=2)
        
        # 4. Find the Largest Contour (The fused grid)
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return None
            
        # Find the single biggest blob (The Grid)
        largest_cnt = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest_cnt)
        
        # Sanity check: It must cover at least 10% of the screen
        if area < (w * h) * 0.1:
            return None
            
        # 5. Approximate to 4 Corners
        peri = cv2.arcLength(largest_cnt, True)
        # Use a looser epsilon (0.05) to accommodate the rough dilated shape
        approx = cv2.approxPolyDP(largest_cnt, 0.05 * peri, True)
        
        if len(approx) == 4:
            # Found it directly!
            corners = approx.reshape(4, 2).astype(np.float32)
        else:
            # If we got 5-6 points (due to noise), find the Convex Hull first
            hull = cv2.convexHull(largest_cnt)
            peri_hull = cv2.arcLength(hull, True)
            approx_hull = cv2.approxPolyDP(hull, 0.02 * peri_hull, True)
            
            if len(approx_hull) == 4:
                corners = approx_hull.reshape(4, 2).astype(np.float32)
            else:
                # Fallback: Just take the bounding rect, rotated if necessary
                rect = cv2.minAreaRect(largest_cnt)
                box = cv2.boxPoints(rect)
                corners = np.float32(box)

        # 6. Safety Expansion (Optional but recommended)
        # The morphological dilation shrinks the "insides" slightly. 
        # We can push the corners out by ~5-10 pixels to be safe.
        corners = self._expand_corners(corners, w, h, padding=10)

        # Add offsets back
        corners[:, 0] += x_off
        corners[:, 1] += y_off
        
        return self._order_corners(corners)

    def _expand_corners(self, corners, w, h, padding=10):
        """Pushes the corners outward slightly to ensure we capture the edge ink."""
        center = np.mean(corners, axis=0)
        
        expanded = []
        for pt in corners:
            # Vector from center to corner
            vec = pt - center
            # Normalize
            length = np.linalg.norm(vec)
            if length > 0:
                vec /= length
                # Add padding
                new_pt = center + vec * (length + padding)
                
                # Clip to image bounds
                new_pt[0] = np.clip(new_pt[0], 0, w)
                new_pt[1] = np.clip(new_pt[1], 0, h)
                expanded.append(new_pt)
            else:
                expanded.append(pt)
                
        return np.array(expanded, dtype=np.float32)
    
    def _order_corners(self, pts):
        """Helper to order corners: TL, TR, BR, BL"""
        rect = np.zeros((4, 2), dtype="float32")
        s = pts.sum(axis=1)
        rect[0] = pts[np.argmin(s)] # Top-Left
        rect[2] = pts[np.argmax(s)] # Bottom-Right
        diff = np.diff(pts, axis=1)
        rect[1] = pts[np.argmin(diff)] # Top-Right
        rect[3] = pts[np.argmax(diff)] # Bottom-Left
        return rect

    def _find_grid_lines_via_projection(self):
        """
        ROBUST METHOD: Histogram Projection
        1. Rotate image to be upright
        2. Sum pixels along rows/cols to find 'peaks' (grid lines)
        3. Select the strongest peaks that form a 3x3 grid pattern
        """
        # 1. Rotate the entire gradient image to be upright
        h, w = self.coarse_region['height'], self.coarse_region['width']
        x_off, y_off = self.coarse_region['x'], self.coarse_region['y']
        
        # Get ROI
        roi = self.gray[y_off:y_off+h, x_off:x_off+w]
        
        # Use simple edge detection/inversion so lines are bright
        binary = cv2.adaptiveThreshold(roi, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                      cv2.THRESH_BINARY_INV, 11, 2)
        
        # Rotate this ROI to be perfectly upright
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, self.grid_rotation, 1.0)
        rotated_bin = cv2.warpAffine(binary, M, (w, h))
        
        # 2. Horizontal Projection (Sum along rows -> gives Y coordinates of lines)
        # We sum axis=1 (columns) to get a value for each row
        row_sums = np.sum(rotated_bin, axis=1)
        
        # 3. Vertical Projection (Sum along cols -> gives X coordinates of lines)
        col_sums = np.sum(rotated_bin, axis=0)
        
        # 4. Find Peaks (The Grid Lines)
        # We expect 4 big peaks: Top, Inner-Top, Inner-Bottom, Bottom
        
        def find_peaks(data, min_dist):
            # Simple peak finding: value must be larger than neighbors
            peaks = []
            threshold = np.max(data) * 0.3  # Peak must be at least 30% of max
            
            for i in range(1, len(data)-1):
                if data[i] > threshold and data[i] > data[i-1] and data[i] > data[i+1]:
                    peaks.append(i)
            
            # Filter peaks that are too close (duplicate detection fix)
            clean_peaks = []
            if peaks:
                clean_peaks.append(peaks[0])
                for p in peaks[1:]:
                    if p - clean_peaks[-1] > min_dist:
                        clean_peaks.append(p)
                    else:
                        # Keep the stronger one
                        if data[p] > data[clean_peaks[-1]]:
                            clean_peaks.pop()
                            clean_peaks.append(p)
            return clean_peaks

        # Minimum distance: 10% of image dimension (prevents the "tiny box" bug)
        y_peaks = find_peaks(row_sums, min_dist=h//12)
        x_peaks = find_peaks(col_sums, min_dist=w//12)
        
        print(f"  Found {len(x_peaks)} vertical peaks and {len(y_peaks)} horizontal peaks")
        
        # 5. Select the Inner Dividers
        # Ideally we want the two peaks closest to 1/3 and 2/3
        
        def get_best_pair(peaks, dimension):
            if len(peaks) < 2: 
                return None
            
            target1 = dimension * 0.33
            target2 = dimension * 0.66
            
            best_p1 = min(peaks, key=lambda x: abs(x - target1))
            best_p2 = min(peaks, key=lambda x: abs(x - target2))
            
            if best_p1 == best_p2: # Should not happen due to min_dist, but safety check
                 return None
                 
            return sorted([best_p1, best_p2])

        y_pair = get_best_pair(y_peaks, h)
        x_pair = get_best_pair(x_peaks, w)
        
        if not y_pair or not x_pair:
             raise ValueError("Could not identify clear grid pattern from projection")

        # 6. Map back to original (rotated) coordinates
        # We found y1, y2 in the *upright* image. We need to convert these lines
        # back to the tilted image space.
        
        # Store as "dividers" for the rest of your pipeline
        # (We convert them to line segments for visualization)
        
        def to_rotated_segment(u, is_horizontal):
            # u is y-coord (if horiz) or x-coord (if vert) in upright space
            if is_horizontal:
                # Upright segment: (0, u) to (w, u)
                p1 = np.array([0, u, 1])
                p2 = np.array([w, u, 1])
            else:
                # Upright segment: (u, 0) to (u, h)
                p1 = np.array([u, 0, 1])
                p2 = np.array([u, h, 1])
            
            # Inverse Rotation Matrix
            M_inv = cv2.getRotationMatrix2D(center, -self.grid_rotation, 1.0) # Note negative sign
            
            # Rotate points back
            p1_rot = M_inv @ p1.T
            p2_rot = M_inv @ p2.T
            
            return (int(p1_rot[0]), int(p1_rot[1]), int(p2_rot[0]), int(p2_rot[1]))

        self.h_dividers = [ {'segment': to_rotated_segment(y, True)} for y in y_pair ]
        self.v_dividers = [ {'segment': to_rotated_segment(x, False)} for x in x_pair ]
        
        print("✓ Projection analysis successful")

    def _measure_thickness(self, roi_gray: np.ndarray,
                          x1: int, y1: int, x2: int, y2: int) -> float:
        """Measure line thickness perpendicular to direction."""
        mid_x = int((x1 + x2) / 2)
        mid_y = int((y1 + y2) / 2)
        
        dx = x2 - x1
        dy = y2 - y1
        length = np.sqrt(dx**2 + dy**2)
        
        if length < 1:
            return 1.0
        
        perp_dx = -dy / length
        perp_dy = dx / length
        
        dark_count = 0
        search_range = 15
        
        for dist in range(-search_range, search_range + 1):
            sx = int(mid_x + dist * perp_dx)
            sy = int(mid_y + dist * perp_dy)
            
            if 0 <= sx < roi_gray.shape[1] and 0 <= sy < roi_gray.shape[0]:
                if roi_gray[sy, sx] < 100:
                    dark_count += 1
        
        return float(dark_count)
    
    # # def _select_2_internal_dividers(self, candidates: List[Dict],
    #                                orientation: str, w: int, h: int) -> List[Dict]:
    #     """
    #     Select 2 INTERNAL dividers (not edges).
        
    #     KEY: Filter out lines near edges, then select best pair.
    #     """
    #     if len(candidates) < 2:
    #         raise ValueError(f"Not enough {orientation} candidates: {len(candidates)}")
        
    #     # Filter out edge lines
    #     edge_margin = min(w, h) * 0.15  # Lines within 15% of edge
    #     filtered = []
        
    #     for cand in candidates:
    #         x1, y1, x2, y2 = cand['segment']
    #         mid_x = (x1 + x2) / 2
    #         mid_y = (y1 + y2) / 2
            
    #         if orientation == 'horizontal':
    #             # Check if too close to top or bottom edge
    #             if mid_y < edge_margin or mid_y > h - edge_margin:
    #                 continue  # Skip edge lines
    #         else:
    #             # Check if too close to left or right edge
    #             if mid_x < edge_margin or mid_x > w - edge_margin:
    #                 continue  # Skip edge lines
            
    #         filtered.append(cand)
        
    #     if len(filtered) < 2:
    #         print(f"  Warning: Only {len(filtered)} internal {orientation} lines after edge filtering")
    #         # Fallback: use all candidates
    #         filtered = candidates
        
    #     # Sort by thickness
    #     filtered.sort(key=lambda x: x['thickness'], reverse=True)
        
    #     # Find pair that divides space into thirds
    #     dimension = h if orientation == 'horizontal' else w
    #     expected_pos1 = dimension / 3
    #     expected_pos2 = 2 * dimension / 3
        
    #     best_score = float('inf')
    #     best_pair = None
        
    #     top_candidates = filtered[:min(6, len(filtered))]
        
    #     for i in range(len(top_candidates)):
    #         for j in range(i + 1, len(top_candidates)):
    #             c1, c2 = top_candidates[i], top_candidates[j]
                
    #             # Get positions
    #             x1, y1, x2, y2 = c1['segment']
    #             pos1 = (y1 + y2) / 2 if orientation == 'horizontal' else (x1 + x2) / 2
                
    #             x1, y1, x2, y2 = c2['segment']
    #             pos2 = (y1 + y2) / 2 if orientation == 'horizontal' else (x1 + x2) / 2
                
    #             pos1, pos2 = min(pos1, pos2), max(pos1, pos2)
                
    #             # Score
    #             score = abs(pos1 - expected_pos1) + abs(pos2 - expected_pos2)
    #             score -= (c1['thickness'] + c2['thickness']) * 0.3
                
    #             if score < best_score:
    #                 best_score = score
    #                 best_pair = [c1, c2] if pos1 == ((c1['segment'][1] + c1['segment'][3]) / 2 if orientation == 'horizontal' else (c1['segment'][0] + c1['segment'][2]) / 2) else [c2, c1]
        
    #     if best_pair is None:
    #         best_pair = filtered[:2]
        
    #     return best_pair
    

    # def _select_2_internal_dividers(self, candidates: List[Dict],
    #                                orientation: str, w: int, h: int) -> List[Dict]:
    #     """
    #     Select 2 INTERNAL dividers that are SPATIALLY SEPARATED.
    #     """
    #     if len(candidates) < 2:
    #         # Fallback: Create artificial candidates if detection failed
    #         print(f"Warning: Not enough candidates for {orientation}, using fallback.")
    #         dim = h if orientation == 'horizontal' else w
    #         return [
    #             {'segment': (0, dim//3, w, dim//3), 'thickness': 5, 'length': w, 'angle': 0},
    #             {'segment': (0, 2*dim//3, w, 2*dim//3), 'thickness': 5, 'length': w, 'angle': 0}
    #         ]
        
    #     # Sort by thickness (prioritize strong lines)
    #     candidates.sort(key=lambda x: x['thickness'], reverse=True)
        
    #     # Take the best line as the first anchor
    #     best_line = candidates[0]
    #     best_pair = None
    #     best_score = float('inf')
        
    #     # Calculate dimension (width or height)
    #     dimension = h if orientation == 'horizontal' else w
        
    #     # We expect the distance between dividers to be roughly 1/3 of the image
    #     min_dist = dimension * 0.20  # Minimum 20% of screen size apart
    #     max_dist = dimension * 0.45  # Maximum 45% of screen size apart
        
    #     # Find a second line that is the correct distance away from the first
    #     for i in range(1, len(candidates)):
    #         candidate = candidates[i]
            
    #         # Get positions (average of coordinates)
    #         if orientation == 'horizontal':
    #             pos1 = (best_line['segment'][1] + best_line['segment'][3]) / 2
    #             pos2 = (candidate['segment'][1] + candidate['segment'][3]) / 2
    #         else:
    #             pos1 = (best_line['segment'][0] + best_line['segment'][2]) / 2
    #             pos2 = (candidate['segment'][0] + candidate['segment'][2]) / 2
                
    #         dist = abs(pos1 - pos2)
            
    #         # CHECK: Is the distance valid for a Sudoku grid?
    #         if min_dist < dist < max_dist:
    #             # This is a valid pair!
    #             best_pair = [best_line, candidate]
    #             break
        
    #     # If we didn't find a pair using the "best" line, try a brute force search
    #     if best_pair is None:
    #         for i in range(len(candidates)):
    #             for j in range(i + 1, len(candidates)):
    #                 if orientation == 'horizontal':
    #                     p1 = (candidates[i]['segment'][1] + candidates[i]['segment'][3]) / 2
    #                     p2 = (candidates[j]['segment'][1] + candidates[j]['segment'][3]) / 2
    #                 else:
    #                     p1 = (candidates[i]['segment'][0] + candidates[i]['segment'][2]) / 2
    #                     p2 = (candidates[j]['segment'][0] + candidates[j]['segment'][2]) / 2
                    
    #                 dist = abs(p1 - p2)
    #                 if min_dist < dist < max_dist:
    #                     best_pair = [candidates[i], candidates[j]]
    #                     break
    #             if best_pair: break
        
    #     # Ultimate fallback if no pair found: just take 1/3 and 2/3 of screen
    #     if best_pair is None:
    #         print(f"  FAILED to find separated {orientation} pair. Using default locations.")
    #         dim = h if orientation == 'horizontal' else w
    #         # Create synthetic lines at 33% and 66%
    #         c1 = candidates[0].copy()
    #         c2 = candidates[0].copy()
    #         # ... (Logic to construct synthetic lines would go here, 
    #         # but usually finding *any* pair is better than this)
    #         best_pair = candidates[:2]

    #     return best_pair
    
    def _select_2_internal_dividers(self, candidates: List[Dict],
                                   orientation: str, w: int, h: int) -> List[Dict]:
        """
        ROBUST SELECTION STRATEGY:
        1. Cluster nearby lines to remove "double edge" duplicates.
        2. Force selection of lines that are physically separated by ~1/3 of the screen.
        """
        if len(candidates) < 2:
            print(f"  ⚠ Not enough {orientation} lines to select from.")
            return candidates # Return what we have, or handle error upstream

        # --- STEP 1: MERGE CLOSE LINES (The "Phantom Twin" Fix) ---
        # If two lines are within 5% of the screen dimension, they are the SAME line.
        dimension = h if orientation == 'horizontal' else w
        merge_threshold = dimension * 0.05 
        
        # Sort by position
        if orientation == 'horizontal':
            candidates.sort(key=lambda c: (c['segment'][1] + c['segment'][3])/2)
        else:
            candidates.sort(key=lambda c: (c['segment'][0] + c['segment'][2])/2)
            
        merged = []
        if candidates:
            current_group = [candidates[0]]
            
            for i in range(1, len(candidates)):
                curr = candidates[i]
                prev = current_group[-1]
                
                # Get positions
                if orientation == 'horizontal':
                    pos_curr = (curr['segment'][1] + curr['segment'][3])/2
                    pos_prev = (prev['segment'][1] + prev['segment'][3])/2
                else:
                    pos_curr = (curr['segment'][0] + curr['segment'][2])/2
                    pos_prev = (prev['segment'][0] + prev['segment'][2])/2
                
                if abs(pos_curr - pos_prev) < merge_threshold:
                    current_group.append(curr)
                else:
                    # Merge the group into one "average" line
                    merged.append(self._merge_candidate_group(current_group))
                    current_group = [curr]
            
            # Don't forget the last group
            merged.append(self._merge_candidate_group(current_group))
            
        print(f"  Merged {len(candidates)} raw lines into {len(merged)} unique grid lines.")

        # --- STEP 2: FIND THE BEST 1/3 and 2/3 PAIR ---
        # We know the inner grid lines MUST be around 33% and 66% of the image.
        target_1 = dimension * 0.33
        target_2 = dimension * 0.66
        
        best_pair = None
        min_error = float('inf')
        
        # We need exactly 2 lines. Iterate all pairs in our clean merged list.
        # If we only have 2 lines left, take them!
        if len(merged) == 2:
            return merged
        
        if len(merged) < 2:
             # Fallback: If we merged everything into 1 line, we failed.
             return candidates[:2]

        for i in range(len(merged)):
            for j in range(i + 1, len(merged)):
                l1 = merged[i]
                l2 = merged[j]
                
                if orientation == 'horizontal':
                    p1 = (l1['segment'][1] + l1['segment'][3])/2
                    p2 = (l2['segment'][1] + l2['segment'][3])/2
                else:
                    p1 = (l1['segment'][0] + l1['segment'][2])/2
                    p2 = (l2['segment'][0] + l2['segment'][2])/2
                
                # Check distances to ideal 1/3 and 2/3 positions
                # Case A: l1 is top/left, l2 is bottom/right
                err_a = (abs(p1 - target_1) + abs(p2 - target_2))
                # Case B: l2 is top/left, l1 is bottom/right
                err_b = (abs(p2 - target_1) + abs(p1 - target_2))
                
                total_error = min(err_a, err_b)
                
                # Penalize lines that are too close together (The "Collapse" Check)
                dist = abs(p1 - p2)
                if dist < dimension * 0.20: # If lines are closer than 20% of screen
                    total_error += 1000 # Massive penalty
                
                if total_error < min_error:
                    min_error = total_error
                    best_pair = [l1, l2]

        return best_pair

    def _merge_candidate_group(self, group: List[Dict]) -> Dict:
        """Helper to average a group of duplicate lines."""
        if len(group) == 1: return group[0]
        
        # Average the coordinates
        x1 = np.mean([c['segment'][0] for c in group])
        y1 = np.mean([c['segment'][1] for c in group])
        x2 = np.mean([c['segment'][2] for c in group])
        y2 = np.mean([c['segment'][3] for c in group])
        
        # Keep the max thickness found
        thick = max([c['thickness'] for c in group])
        
        return {
            'segment': (int(x1), int(y1), int(x2), int(y2)),
            'thickness': thick,
            'angle': group[0]['angle'] # Assume similar angles
        }
    
    def _refine_segment(self, divider: Dict, roi_gray: np.ndarray) -> Dict:
        """
        Refine segment endpoints using pixel-level analysis.
        
        Strategy: Look for dark pixels along the line direction.
        """
        x1, y1, x2, y2 = divider['segment']
        
        # Direction vector
        dx = x2 - x1
        dy = y2 - y1
        length = np.sqrt(dx**2 + dy**2)
        
        if length < 1:
            return divider
        
        dx_norm = dx / length
        dy_norm = dy / length
        
        # Scan along line to find dark pixel extent
        # Start from center and go both directions
        mid_x = (x1 + x2) / 2
        mid_y = (y1 + y2) / 2
        
        # Search backward (toward x1, y1)
        start_found = False
        for dist in range(0, int(length), 2):
            sx = int(mid_x - dist * dx_norm)
            sy = int(mid_y - dist * dy_norm)
            
            if sx < 0 or sx >= roi_gray.shape[1] or sy < 0 or sy >= roi_gray.shape[0]:
                break
            
            if roi_gray[sy, sx] < 100:
                refined_x1, refined_y1 = sx, sy
                start_found = True
            else:
                if start_found:
                    break
        
        # Search forward (toward x2, y2)
        end_found = False
        for dist in range(0, int(length), 2):
            sx = int(mid_x + dist * dx_norm)
            sy = int(mid_y + dist * dy_norm)
            
            if sx < 0 or sx >= roi_gray.shape[1] or sy < 0 or sy >= roi_gray.shape[0]:
                break
            
            if roi_gray[sy, sx] < 100:
                refined_x2, refined_y2 = sx, sy
                end_found = True
            else:
                if end_found:
                    break
        
        # Update segment
        if start_found and end_found:
            divider['segment'] = (refined_x1, refined_y1, refined_x2, refined_y2)
        
        return divider
    
    def _calculate_corners(self) -> np.ndarray:
        """Stage 4: Calculate corners from refined segments."""
        if len(self.h_dividers) < 2 or len(self.v_dividers) < 2:
            raise ValueError("Need 2 horizontal and 2 vertical dividers")
        
        # Get segments
        h1_seg = self.h_dividers[0]['segment']
        h2_seg = self.h_dividers[1]['segment']
        v1_seg = self.v_dividers[0]['segment']
        v2_seg = self.v_dividers[1]['segment']
        
        # Calculate centers
        h1_center = ((h1_seg[0] + h1_seg[2]) / 2, (h1_seg[1] + h1_seg[3]) / 2)
        h2_center = ((h2_seg[0] + h2_seg[2]) / 2, (h2_seg[1] + h2_seg[3]) / 2)
        v1_center = ((v1_seg[0] + v1_seg[2]) / 2, (v1_seg[1] + v1_seg[3]) / 2)
        v2_center = ((v2_seg[0] + v2_seg[2]) / 2, (v2_seg[1] + v2_seg[3]) / 2)
        
        # Calculate spacing
        h_distance = np.sqrt((h2_center[0] - h1_center[0])**2 + 
                            (h2_center[1] - h1_center[1])**2)
        row_spacing = h_distance / 3
        
        v_distance = np.sqrt((v2_center[0] - v1_center[0])**2 + 
                            (v2_center[1] - v1_center[1])**2)
        col_spacing = v_distance / 3
        
        print(f"  Spacing: row={row_spacing:.1f}px, col={col_spacing:.1f}px")
        
        # Direction vectors
        h_dx = (h1_seg[2] - h1_seg[0])
        h_dy = (h1_seg[3] - h1_seg[1])
        h_len = np.sqrt(h_dx**2 + h_dy**2)
        h_dx /= h_len
        h_dy /= h_len
        
        v_dx = (v1_seg[2] - v1_seg[0])
        v_dy = (v1_seg[3] - v1_seg[1])
        v_len = np.sqrt(v_dx**2 + v_dy**2)
        v_dx /= v_len
        v_dy /= v_len
        
        # Perpendiculars
        h_perp_x = -h_dy
        h_perp_y = h_dx
        
        v_perp_x = -v_dy
        v_perp_y = v_dx
        
        # Boundary positions
        top_x = h1_center[0] + h_perp_x * (3 * row_spacing)
        top_y = h1_center[1] + h_perp_y * (3 * row_spacing)
        
        bottom_x = h2_center[0] - h_perp_x * (3 * row_spacing)
        bottom_y = h2_center[1] - h_perp_y * (3 * row_spacing)
        
        left_x = v1_center[0] + v_perp_x * (3 * col_spacing)
        left_y = v1_center[1] + v_perp_y * (3 * col_spacing)
        
        right_x = v2_center[0] - v_perp_x * (3 * col_spacing)
        right_y = v2_center[1] - v_perp_y * (3 * col_spacing)
        
        # Line equations
        def point_dir_to_line(px, py, dx, dy):
            a = -dy
            b = dx
            c = -(a * px + b * py)
            return (a, b, c)
        
        top_line = point_dir_to_line(top_x, top_y, h_dx, h_dy)
        bottom_line = point_dir_to_line(bottom_x, bottom_y, h_dx, h_dy)
        left_line = point_dir_to_line(left_x, left_y, v_dx, v_dy)
        right_line = point_dir_to_line(right_x, right_y, v_dx, v_dy)
        
        # Intersections
        def line_intersection(line1, line2):
            a1, b1, c1 = line1
            a2, b2, c2 = line2
            det = a1 * b2 - a2 * b1
            if abs(det) < 1e-10:
                return (0, 0)
            x = (b1 * c2 - b2 * c1) / det
            y = (a2 * c1 - a1 * c2) / det
            return (x, y)
        
        corners = np.array([
            line_intersection(left_line, top_line),
            line_intersection(right_line, top_line),
            line_intersection(right_line, bottom_line),
            line_intersection(left_line, bottom_line)
        ], dtype=np.float32)
        
        # Add offset
        offset_x = self.coarse_region['x']
        offset_y = self.coarse_region['y']
        corners[:, 0] += offset_x
        corners[:, 1] += offset_y
        
        # Constrain
        h_img, w_img = self.image.shape[:2]
        corners[:, 0] = np.clip(corners[:, 0], 0, w_img - 1)
        corners[:, 1] = np.clip(corners[:, 1], 0, h_img - 1)
        
        return corners
    
    def visualize_detection(self) -> np.ndarray:
        """Visualize with refined finite segments."""
        vis = self.image.copy()
        
        offset_x = self.coarse_region['x']
        offset_y = self.coarse_region['y']
        
        # Draw horizontal dividers (RED)
        for divider in self.h_dividers:
            x1, y1, x2, y2 = divider['segment']
            cv2.line(vis, (x1 + offset_x, y1 + offset_y), 
                    (x2 + offset_x, y2 + offset_y), (0, 0, 255), 4)
        
        # Draw vertical dividers (BLUE)
        for divider in self.v_dividers:
            x1, y1, x2, y2 = divider['segment']
            cv2.line(vis, (x1 + offset_x, y1 + offset_y), 
                    (x2 + offset_x, y2 + offset_y), (255, 0, 0), 4)
        
        # Draw grid (GREEN)
        if self.grid_corners is not None:
            pts = self.grid_corners.astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(vis, [pts], True, (0, 255, 0), 4)
            
            colors = [(0, 255, 0), (0, 255, 255), (0, 0, 255), (255, 0, 0)]
            for i, (corner, color) in enumerate(zip(self.grid_corners, colors)):
                pt = tuple(corner.astype(int))
                cv2.circle(vis, pt, 12, color, -1)
                cv2.circle(vis, pt, 14, (255, 255, 255), 2)
                cv2.putText(vis, str(i), (pt[0]-6, pt[1]+6),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        cv2.putText(vis, f"Rotation: {self.grid_rotation:.1f}deg", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(vis, "Refined Finite Segments", (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return vis
    
    def extract_and_warp_grid(self, output_size: int = 450) -> np.ndarray:
        if self.grid_corners is None:
            self.find_sudoku_grid()
        
        dst = np.array([
            [0, 0],
            [output_size - 1, 0],
            [output_size - 1, output_size - 1],
            [0, output_size - 1]
        ], dtype=np.float32)
        
        M = cv2.getPerspectiveTransform(self.grid_corners, dst)
        warped = cv2.warpPerspective(self.image, M, (output_size, output_size))
        
        return warped
    
    def extract_cells(self, grid_size: int = 450):
        warped = self.extract_and_warp_grid(grid_size)
        cell_size = grid_size // 9
        
        cells = []
        for row in range(9):
            row_cells = []
            for col in range(9):
                pad = 5
                y1 = row * cell_size + pad
                y2 = (row + 1) * cell_size - pad
                x1 = col * cell_size + pad
                x2 = (col + 1) * cell_size - pad
                
                cell = warped[y1:y2, x1:x2]
                row_cells.append(cell)
            cells.append(row_cells)
        
        return cells
    
    def preprocess_for_ocr(self, cell: np.ndarray) -> np.ndarray:
        if len(cell.shape) == 3:
            gray = cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY)
        else:
            gray = cell.copy()
        
        denoised = cv2.fastNlMeansDenoising(gray, h=10)
        thresh = cv2.adaptiveThreshold(denoised, 255,
                                       cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY, 11, 2)
        
        if np.mean(thresh) < 127:
            thresh = cv2.bitwise_not(thresh)
        
        kernel = np.ones((2, 2), np.uint8)
        cleaned = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
        
        return cleaned
    
    # def extract_cells_smart(self, output_size=450):
    #     """
    #     SMART SLICING: Scans the warped image to find exactly where the 
    #     grid lines are, rather than assuming they are perfectly spaced.
    #     """
    #     # 1. Warp the grid (using the slightly padded box)
    #     warped = self.extract_and_warp_grid(output_size)
        
    #     # 2. Preprocess to find lines
    #     gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    #     # Invert: Lines become bright, background dark
    #     thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
    #                                   cv2.THRESH_BINARY_INV, 11, 2)
        
    #     # 3. Project to finding grid peaks
    #     # Sum pixels along rows and cols
    #     row_sums = np.sum(thresh, axis=1)
    #     col_sums = np.sum(thresh, axis=0)
        
    #     # Helper: Find the 10 cuts (borders)
    #     def get_cuts(signal, length):
    #         # We expect 9 cells, so 10 cuts (0 to 9)
    #         step = length / 9
    #         cuts = []
            
    #         # For each expected border position...
    #         for i in range(10):
    #             expected = int(i * step)
    #             # Search +/- 15 pixels for the strongest line signal
    #             start = max(0, expected - 15)
    #             end = min(length, expected + 15)
    #             # If we are at edges (0 or 9), just take the edge
    #             if i == 0: 
    #                 cuts.append(0)
    #             elif i == 9:
    #                 cuts.append(length)
    #             else:
    #                 # Find the local max (center of the grid line)
    #                 local_region = signal[start:end]
    #                 if len(local_region) > 0:
    #                     peak = start + np.argmax(local_region)
    #                     cuts.append(peak)
    #                 else:
    #                     cuts.append(expected)
    #         return cuts

    #     row_cuts = get_cuts(row_sums, output_size)
    #     col_cuts = get_cuts(col_sums, output_size)
        
    #     # 4. Extract Cells using these Dynamic Cuts
    #     cells = []
    #     for r in range(9):
    #         row_cells = []
    #         for c in range(9):
    #             y1, y2 = row_cuts[r], row_cuts[r+1]
    #             x1, x2 = col_cuts[c], col_cuts[c+1]
                
    #             # CRITICAL: Crop INSIDE the cut lines to remove the border ink
    #             # We discard 4 pixels from each side to leave just the clean number
    #             margin = 4
    #             cell = warped[y1+margin : y2-margin, x1+margin : x2-margin]
                
    #             # Safety check for empty/tiny cells
    #             if cell.shape[0] < 10 or cell.shape[1] < 10:
    #                 cell = np.zeros((50, 50, 3), dtype=np.uint8) # Blank
                    
    #             row_cells.append(cell)
    #         cells.append(row_cells)
        
    #     return cells
    
    # def extract_cells_smart(self, output_size=450):
    #     """
    #     GRID-LOCKED SLICING:
    #     1. Warps the grid (with padding).
    #     2. Scans to find the REAL Left/Right and Top/Bottom grid lines.
    #     3. Interpolates the inner lines based on the outer limits.
    #     4. Crops strictly INSIDE the lines to remove borders.
    #     """
    #     # 1. Warp (we keep the padded view to ensure no data loss)
    #     warped = self.extract_and_warp_grid(output_size)
        
    #     # 2. Find the "True" Grid Boundaries in the warped image
    #     gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    #     # Invert: Lines = Bright
    #     thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
    #                                   cv2.THRESH_BINARY_INV, 11, 2)
        
    #     row_sums = np.sum(thresh, axis=1) # Scan Y
    #     col_sums = np.sum(thresh, axis=0) # Scan X
        
    #     def find_outer_limits(signal, length):
    #         # We expect the grid to be roughly in the middle.
    #         # Find the first strong peak after 5% and last strong peak before 95%
    #         threshold = np.max(signal) * 0.4
            
    #         first_idx = 0
    #         last_idx = length - 1
            
    #         # Scan for First Line
    #         for i in range(int(length * 0.02), int(length * 0.2)):
    #             if signal[i] > threshold:
    #                 first_idx = i
    #                 break
                    
    #         # Scan for Last Line (backwards)
    #         for i in range(length - int(length * 0.02), int(length * 0.8), -1):
    #             if signal[i] > threshold:
    #                 last_idx = i
    #                 break
            
    #         return first_idx, last_idx

    #     # Get the actual pixel coordinates of the grid ink
    #     y_start, y_end = find_outer_limits(row_sums, output_size)
    #     x_start, x_end = find_outer_limits(col_sums, output_size)
        
    #     # 3. Calculate "Virtual" Grid Lines
    #     # We assume the 9 cells are equally spaced between these start/end points
    #     cell_height = (y_end - y_start) / 9.0
    #     cell_width = (x_end - x_start) / 9.0
        
    #     cells = []
    #     for r in range(9):
    #         row_cells = []
    #         for c in range(9):
    #             # Calculate exact cut lines
    #             y1 = int(y_start + r * cell_height)
    #             y2 = int(y_start + (r + 1) * cell_height)
    #             x1 = int(x_start + c * cell_width)
    #             x2 = int(x_start + (c + 1) * cell_width)
                
    #             # CRITICAL: Crop INSIDE these lines.
    #             # Grid lines are usually ~3-5 pixels thick. We assume center alignment.
    #             # We crop 6 pixels in to guarantee the black border is gone.
    #             margin_h = 6
    #             margin_w = 6
                
    #             # Safe crop
    #             crop_y1 = min(max(y1 + margin_h, 0), output_size)
    #             crop_y2 = min(max(y2 - margin_h, 0), output_size)
    #             crop_x1 = min(max(x1 + margin_w, 0), output_size)
    #             crop_x2 = min(max(x2 - margin_w, 0), output_size)
                
    #             cell = warped[crop_y1:crop_y2, crop_x1:crop_x2]
                
    #             # Handle tiny errors
    #             if cell.shape[0] < 5 or cell.shape[1] < 5:
    #                 cell = np.zeros((40, 40, 3), dtype=np.uint8)
                    
    #             row_cells.append(cell)
    #         cells.append(row_cells)
        
    #     return cells

    # def extract_cells_smart(self, output_size=450):

    #     """
    #     GRID-LOCKED SLICING (WITH DEBUG VISUALIZATION):
    #     1. Warps the grid.
    #     2. Scans for REAL grid boundaries.
    #     3. Visualizes the cut lines on a debug image.
    #     4. Extracts cells.
    #     """
    #     # 1. Warp
    #     warped = self.extract_and_warp_grid(output_size)
        
    #     # Prepare Debug Image (Color)
    #     if len(warped.shape) == 2:
    #         debug_view = cv2.cvtColor(warped, cv2.COLOR_GRAY2BGR)
    #     else:
    #         debug_view = warped.copy()

    #     # 2. Find "True" Grid Boundaries
    #     gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    #     thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
    #                                   cv2.THRESH_BINARY_INV, 11, 2)
        
    #     row_sums = np.sum(thresh, axis=1)
    #     col_sums = np.sum(thresh, axis=0)
        
    #     def find_outer_limits(signal, length):
    #         threshold = np.max(signal) * 0.4
    #         first_idx = 0
    #         last_idx = length - 1
            
    #         # Scan forward for first line
    #         for i in range(int(length * 0.02), int(length * 0.2)):
    #             if signal[i] > threshold:
    #                 first_idx = i
    #                 break
            
    #         # Scan backward for last line
    #         for i in range(length - int(length * 0.02), int(length * 0.8), -1):
    #             if signal[i] > threshold:
    #                 last_idx = i
    #                 break
    #         return first_idx, last_idx

    #     y_start, y_end = find_outer_limits(row_sums, output_size)
    #     x_start, x_end = find_outer_limits(col_sums, output_size)
        
    #     # VISUALIZATION: Draw the "Active Grid Area" box (Green)
    #     cv2.rectangle(debug_view, (x_start, y_start), (x_end, y_end), (0, 255, 0), 2)

    #     # 3. Calculate Virtual Lines & Extract
    #     cell_height = (y_end - y_start) / 9.0
    #     cell_width = (x_end - x_start) / 9.0
        
    #     cells = []
    #     for r in range(9):
    #         row_cells = []
            
    #         # Draw Horizontal Line (Red) - Top of this row
    #         y_line = int(y_start + r * cell_height)
    #         cv2.line(debug_view, (0, y_line), (output_size, y_line), (0, 0, 255), 1)
            
    #         for c in range(9):
    #             # Draw Vertical Line (Blue) - Left of this col
    #             x_line = int(x_start + c * cell_width)
    #             if r == 0: # Only draw verticals once to keep image clean
    #                 cv2.line(debug_view, (x_line, 0), (x_line, output_size), (255, 0, 0), 1)

    #             # Calculate Cut Coordinates
    #             y1 = int(y_start + r * cell_height)
    #             y2 = int(y_start + (r + 1) * cell_height)
    #             x1 = int(x_start + c * cell_width)
    #             x2 = int(x_start + (c + 1) * cell_width)
                
    #             # Crop with Margin (Strictly inside)
    #             margin = 6
    #             crop_y1 = min(max(y1 + margin, 0), output_size)
    #             crop_y2 = min(max(y2 - margin, 0), output_size)
    #             crop_x1 = min(max(x1 + margin, 0), output_size)
    #             crop_x2 = min(max(x2 - margin, 0), output_size)
                
    #             cell = warped[crop_y1:crop_y2, crop_x1:crop_x2]
                
    #             if cell.shape[0] < 5 or cell.shape[1] < 5:
    #                 cell = np.zeros((40, 40, 3), dtype=np.uint8)
                    
    #             row_cells.append(cell)
    #         cells.append(row_cells)
            
    #     # Draw the final bottom and right lines for completeness
    #     cv2.line(debug_view, (0, int(y_end)), (output_size, int(y_end)), (0, 0, 255), 1)
    #     cv2.line(debug_view, (int(x_end), 0), (int(x_end), output_size), (255, 0, 0), 1)

    #     # SAVE THE DEBUG IMAGE
    #     os.makedirs("ocr-debug-cells", exist_ok=True)
    #     cv2.imwrite("ocr-debug-cells/debug_smart_slicing.jpg", debug_view)
    #     print("  ✓ Saved slicing visualization to 'ocr-debug-cells/debug_smart_slicing.jpg'")
        
    #     return cells
    
    # def extract_cells_smart(self, output_size=450):
    #     """
    #     ROBUST SLICING v3 (Edge-Snap Safety):
    #     1. Warps the grid.
    #     2. Scans for grid lines ONLY in the first/last 5% of the image.
    #     3. SAFETY LOCK: If no line is found at the edge (due to glare), 
    #        it snaps to the image boundary (0 or 450) instead of skipping a column.
    #     """
    #     # 1. Warp
    #     warped = self.extract_and_warp_grid(output_size)
        
    #     # Prepare Debug Image
    #     if len(warped.shape) == 2:
    #         debug_view = cv2.cvtColor(warped, cv2.COLOR_GRAY2BGR)
    #     else:
    #         debug_view = warped.copy()

    #     # 2. Preprocess
    #     gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    #     # Low threshold to catch faint lines
    #     thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
    #                                   cv2.THRESH_BINARY_INV, 11, 2)
        
    #     row_sums = np.sum(thresh, axis=1)
    #     col_sums = np.sum(thresh, axis=0)
        
    #     # 3. Robust Boundary Finder
    #     def find_boundary(signal, length, is_start):
    #         # STRICT RULE: The grid ink MUST be within the first/last 5% 
    #         # because we used tight padding in the previous step.
    #         search_limit = int(length * 0.05) 
    #         threshold = np.max(signal) * 0.25 # Sensitive threshold
            
    #         found_idx = -1
            
    #         if is_start:
    #             # Scan 0 -> 5% ONLY
    #             for i in range(search_limit):
    #                 if signal[i] > threshold:
    #                     found_idx = i
    #                     break
    #             # SAFETY LOCK: If not found, assume it starts at 0.
    #             # This prevents skipping the first column/row.
    #             if found_idx == -1: found_idx = 0
    #         else:
    #             # Scan 100% -> 95% ONLY
    #             for i in range(length - 1, length - search_limit, -1):
    #                 if signal[i] > threshold:
    #                     found_idx = i
    #                     break
    #             # SAFETY LOCK: If not found, assume it ends at the edge.
    #             if found_idx == -1: found_idx = length
            
    #         return found_idx

    #     y_start = find_boundary(row_sums, output_size, True)
    #     y_end = find_boundary(row_sums, output_size, False)
    #     x_start = find_boundary(col_sums, output_size, True)
    #     x_end = find_boundary(col_sums, output_size, False)
        
    #     # VISUALIZATION: Draw the "Grid Area" box (Green)
    #     cv2.rectangle(debug_view, (x_start, y_start), (x_end, y_end), (0, 255, 0), 2)

    #     # 4. Slice
    #     cell_width = (x_end - x_start) / 9.0
    #     cell_height = (y_end - y_start) / 9.0
        
    #     cells = []
    #     for r in range(9):
    #         row_cells = []
            
    #         # Debug: Horizontal Cut
    #         y_line = int(y_start + r * cell_height)
    #         cv2.line(debug_view, (0, y_line), (output_size, y_line), (0, 0, 255), 1)
            
    #         for c in range(9):
    #             # Debug: Vertical Cut (draw only once)
    #             if r == 0:
    #                 x_line = int(x_start + c * cell_width)
    #                 cv2.line(debug_view, (x_line, 0), (x_line, output_size), (255, 0, 0), 1)

    #             # Calculate Exact Cut
    #             y1 = int(y_start + r * cell_height)
    #             y2 = int(y_start + (r + 1) * cell_height)
    #             x1 = int(x_start + c * cell_width)
    #             x2 = int(x_start + (c + 1) * cell_width)
                
    #             # CROP INSIDE (Margin 4px) to remove grid ink
    #             margin = 4
    #             crop_y1 = min(max(y1 + margin, 0), output_size)
    #             crop_y2 = min(max(y2 - margin, 0), output_size)
    #             crop_x1 = min(max(x1 + margin, 0), output_size)
    #             crop_x2 = min(max(x2 - margin, 0), output_size)
                
    #             cell = warped[crop_y1:crop_y2, crop_x1:crop_x2]
                
    #             # Tiny cell check
    #             if cell.shape[0] < 10 or cell.shape[1] < 10:
    #                 cell = np.zeros((32, 32, 3), dtype=np.uint8)
                    
    #             row_cells.append(cell)
    #         cells.append(row_cells)
            
    #     # Draw final debug lines
    #     cv2.line(debug_view, (0, int(y_end)), (output_size, int(y_end)), (0, 0, 255), 1)
    #     cv2.line(debug_view, (int(x_end), 0), (int(x_end), output_size), (255, 0, 0), 1)

    #     os.makedirs("ocr-debug-cells", exist_ok=True)
    #     cv2.imwrite("ocr-debug-cells/debug_smart_slicing.jpg", debug_view)
    #     print("  ✓ Saved robust slicing view to 'ocr-debug-cells/debug_smart_slicing.jpg'")
        
    #     return cells
    
    def extract_cells_smart(self, output_size=450):
        """
        FINAL CORRECTED VERSION:
        1. Find where the actual grid content is (exclude padding)
        2. Divide that content area into 9x9
        """
        warped = self.extract_and_warp_grid(output_size)
        
        if len(warped.shape) == 2:
            debug_view = cv2.cvtColor(warped, cv2.COLOR_GRAY2BGR)
        else:
            debug_view = warped.copy()

        gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
        
        # Find the actual content boundaries (where grid+numbers are)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Find where content exists
        rows_with_content = np.where(np.sum(binary, axis=1) > 0)[0]
        cols_with_content = np.where(np.sum(binary, axis=0) > 0)[0]
        
        if len(rows_with_content) == 0 or len(cols_with_content) == 0:
            # Fallback: use entire image
            y_start, y_end = 0, output_size
            x_start, x_end = 0, output_size
        else:
            # Content boundaries
            y_start = rows_with_content[0]
            y_end = rows_with_content[-1]
            x_start = cols_with_content[0]
            x_end = cols_with_content[-1]
        
        # Add tiny buffer (2 pixels) to ensure we don't cut content
        y_start = max(0, y_start - 2)
        y_end = min(output_size, y_end + 2)
        x_start = max(0, x_start - 2)
        x_end = min(output_size, x_end + 2)
        
        print(f"  Content bounds: x=[{x_start}, {x_end}], y=[{y_start}, {y_end}]")
        
        # Draw content boundary (green box)
        cv2.rectangle(debug_view, (x_start, y_start), (x_end, y_end), (0, 255, 0), 2)
        
        # Now divide THIS content area into 9x9
        grid_width = x_end - x_start
        grid_height = y_end - y_start
        
        cell_width = grid_width / 9.0
        cell_height = grid_height / 9.0
        
        print(f"  Cell size: {cell_width:.1f} x {cell_height:.1f} pixels")
        
        cells = []
        for r in range(9):
            row_cells = []
            
            y1 = int(y_start + r * cell_height)
            y2 = int(y_start + (r + 1) * cell_height)
            
            # Debug: draw horizontal line
            cv2.line(debug_view, (0, y1), (output_size, y1), (0, 0, 255), 1)
            
            for c in range(9):
                x1 = int(x_start + c * cell_width)
                x2 = int(x_start + (c + 1) * cell_width)
                
                # Debug: draw vertical line (only on first row)
                if r == 0:
                    cv2.line(debug_view, (x1, 0), (x1, output_size), (255, 0, 0), 1)
                
                # Margin to exclude grid lines (8% of cell size)
                margin_x = max(2, int(cell_width * 0.08))
                margin_y = max(2, int(cell_height * 0.08))
                
                crop_y1 = y1 + margin_y
                crop_y2 = y2 - margin_y
                crop_x1 = x1 + margin_x
                crop_x2 = x2 - margin_x
                
                # Safety bounds check
                crop_y1 = max(0, min(crop_y1, output_size))
                crop_y2 = max(0, min(crop_y2, output_size))
                crop_x1 = max(0, min(crop_x1, output_size))
                crop_x2 = max(0, min(crop_x2, output_size))
                
                cell = warped[crop_y1:crop_y2, crop_x1:crop_x2]
                
                if cell.shape[0] < 5 or cell.shape[1] < 5:
                    cell = np.zeros((32, 32, 3), dtype=np.uint8)
                    
                row_cells.append(cell)
            cells.append(row_cells)
        
        # Draw last lines
        cv2.line(debug_view, (0, y_end), (output_size, y_end), (0, 0, 255), 1)
        cv2.line(debug_view, (x_end, 0), (x_end, output_size), (255, 0, 0), 1)
        
        os.makedirs("ocr-debug-cells", exist_ok=True)
        cv2.imwrite("ocr-debug-cells/debug_smart_slicing.jpg", debug_view)
        print("  ✓ Saved slicing visualization")
        
        return cells

    # ------------------------------------------------
    # Step 5: Clean Cell & Isolate Digit (Refined)
    # ------------------------------------------------
    # def extract_digit_image(self, cell_img: np.ndarray) -> Optional[np.ndarray]:
    #     """
    #     Isolates the digit blob, removes grid noise, and centers the digit 
    #     on a fixed-size square canvas (e.g., 28x28) without distortion.
    #     """
    #     # 1. Preprocess
    #     if len(cell_img.shape) == 3:
    #         gray = cv2.cvtColor(cell_img, cv2.COLOR_BGR2GRAY)
    #     else:
    #         gray = cell_img
            
    #     h, w = gray.shape
        
    #     # 2. Adaptive Threshold (Invert: Text becomes White, BG becomes Black)
    #     # using Gaussian C for better local adaptability
    #     blur = cv2.GaussianBlur(gray, (3, 3), 0)
    #     thresh = cv2.adaptiveThreshold(blur, 255, 
    #                                   cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    #                                   cv2.THRESH_BINARY_INV, 11, 2)

    #     # 3. Aggressive Border Cleaning
    #     # Explicitly kill the pixels near the edge to remove grid line artifacts
    #     margin = int(min(h, w) * 0.015) # 15% margin
    #     cv2.rectangle(thresh, (0, 0), (w, margin), 0, -1)        # Top
    #     cv2.rectangle(thresh, (0, h-margin), (w, h), 0, -1)      # Bottom
    #     cv2.rectangle(thresh, (0, 0), (margin, h), 0, -1)        # Left
    #     cv2.rectangle(thresh, (w-margin, 0), (w, h), 0, -1)      # Right

    #     # 4. Find Contours
    #     contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
    #     if not contours:
    #         return None # Empty cell

    #     # 5. Find the "Digit" Contour
    #     # It should be the largest, but also roughly central.
    #     best_cnt = None
    #     max_area = 0
    #     center_x, center_y = w // 2, h // 2
        
    #     for cnt in contours:
    #         area = cv2.contourArea(cnt)
    #         # Filter noise (too small) and full-cell artifacts (too big)
    #         if area < 50 or area > (w * h * 0.9): 
    #             continue
                
    #         x, y, bw, bh = cv2.boundingRect(cnt)
            
    #         # Distance from center check (optional but helps filter grid noise)
    #         cnt_cx = x + bw // 2
    #         cnt_cy = y + bh // 2
    #         dist = np.sqrt((cnt_cx - center_x)**2 + (cnt_cy - center_y)**2)
            
    #         # Heuristic: Score = Area / (Distance + 1)
    #         # We want large blobs close to the center
    #         if area > max_area:
    #             max_area = area
    #             best_cnt = cnt
                
    #     if best_cnt is None:
    #         return None

    #     # 6. Extract and Aspect-Ratio Preserve Resize
    #     x, y, bw, bh = cv2.boundingRect(best_cnt)
    #     digit_crop = thresh[y:y+bh, x:x+bw]
        
    #     # Prepare a square canvas (similar to MNIST format)
    #     canvas_size = 28
    #     canvas = np.zeros((canvas_size, canvas_size), dtype=np.uint8)
        
    #     # Scale the digit to fit inside canvas_size - padding
    #     pad = 4
    #     target_dim = canvas_size - (2 * pad)
        
    #     scale = target_dim / max(bw, bh)
    #     new_w = int(bw * scale)
    #     new_h = int(bh * scale)
        
    #     digit_resized = cv2.resize(digit_crop, (new_w, new_h), interpolation=cv2.INTER_AREA)
        
    #     # Center the resized digit on the canvas
    #     off_x = (canvas_size - new_w) // 2
    #     off_y = (canvas_size - new_h) // 2
        
    #     canvas[off_y:off_y+new_h, off_x:off_x+new_w] = digit_resized
        
    #     return canvas

    # def extract_digit_image(self, cell_img: np.ndarray) -> Optional[np.ndarray]:
    #     """
    #     ISOLATION STRATEGY: CENTER-BLOB MASKING
    #     1. Threshold the cell.
    #     2. Find all blobs (contours).
    #     3. Pick the ONE blob that is closest to the center of the cell.
    #     4. Draw ONLY that blob on a black canvas (deletes all borders/noise).
    #     5. Center and resize for Tesseract.
    #     """
    #     # 1. Preprocess
    #     if len(cell_img.shape) == 3:
    #         gray = cv2.cvtColor(cell_img, cv2.COLOR_BGR2GRAY)
    #     else:
    #         gray = cell_img.copy()
            
    #     h, w = gray.shape
        
    #     # 2. Adaptive Threshold
    #     # Gaussian C handles lighting gradients better
    #     blur = cv2.GaussianBlur(gray, (3, 3), 0)
    #     thresh = cv2.adaptiveThreshold(blur, 255, 
    #                                   cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    #                                   cv2.THRESH_BINARY_INV, 11, 2)

    #     # 3. Clear the Edges (Detach text from borders)
    #     # We zero out a 4px border to ensure the digit isn't touching the edge
    #     cv2.rectangle(thresh, (0, 0), (w, 4), 0, -1)        
    #     cv2.rectangle(thresh, (0, h-4), (w, h), 0, -1)      
    #     cv2.rectangle(thresh, (0, 0), (4, h), 0, -1)        
    #     cv2.rectangle(thresh, (w-4, 0), (w, h), 0, -1)      

    #     # 4. Find Contours
    #     contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
    #     if not contours:
    #         return None # Empty cell

    #     # 5. Smart Blob Selection (The "Center-Weighted" Score)
    #     # We want a blob that is LARGE and CENTRAL.
    #     center_x, center_y = w // 2, h // 2
    #     best_cnt = None
    #     best_score = 0
        
    #     for cnt in contours:
    #         area = cv2.contourArea(cnt)
    #         # Filter noise
    #         if area < 20: continue 
            
    #         # Get center of the blob
    #         x, y, bw, bh = cv2.boundingRect(cnt)
    #         blob_cx = x + bw / 2
    #         blob_cy = y + bh / 2
            
    #         # Distance from cell center
    #         dist = np.sqrt((blob_cx - center_x)**2 + (blob_cy - center_y)**2)
            
    #         # SCORE: Area weighted by proximity to center.
    #         # (Area) / (Distance + 1) -> Big blobs in middle get huge scores.
    #         # Small blobs or edge blobs get low scores.
    #         score = area / (dist + 1)
            
    #         if score > best_score:
    #             best_score = score
    #             best_cnt = cnt
        
    #     if best_cnt is None:
    #         return None

    #     # 6. MASKING (The Fix for "161")
    #     # Create a pure black canvas
    #     mask = np.zeros_like(thresh)
    #     # Draw ONLY the best digit contour (White on Black)
    #     cv2.drawContours(mask, [best_cnt], -1, 255, -1)
        
    #     # NOW, we operate on 'mask' which contains ONLY the digit.
    #     # The borders (even if they were inside the bounding box) are gone.
        
    #     # 7. Aspect-Ratio Preserved Resizing
    #     x, y, bw, bh = cv2.boundingRect(best_cnt)
    #     digit_crop = mask[y:y+bh, x:x+bw]
        
    #     canvas_size = 28
    #     canvas = np.zeros((canvas_size, canvas_size), dtype=np.uint8)
        
    #     # Scale to fit (leaving padding)
    #     pad = 4
    #     target_dim = canvas_size - (2 * pad)
    #     scale = target_dim / max(bw, bh)
        
    #     new_w = int(bw * scale)
    #     new_h = int(bh * scale)
        
    #     if new_w <= 0 or new_h <= 0: return None
        
    #     digit_resized = cv2.resize(digit_crop, (new_w, new_h), interpolation=cv2.INTER_AREA)
        
    #     # Center on canvas
    #     off_x = (canvas_size - new_w) // 2
    #     off_y = (canvas_size - new_h) // 2
        
    #     canvas[off_y:off_y+new_h, off_x:off_x+new_w] = digit_resized
        
    #     return canvas
    
    # -----------------------------------------
    # Step 6: OCR with Tesseract
    # -----------------------------------------
    # def ocr_single_digit(self, digit_img: np.ndarray) -> int:
    #     """
    #     Runs Tesseract on the pre-processed digit image.
    #     Expects a white digit on black background (or vice versa).
    #     """
    #     if digit_img is None:
    #         return 0
            
    #     # Tesseract works best with Black Text on White Background
    #     # Our pipeline produces White Text on Black BG, so INVERT it.
    #     inverted = cv2.bitwise_not(digit_img)
        
    #     # Add a white border (padding) to make Tesseract happy
    #     # PSM 10 treats the image as a single character
    #     padded = cv2.copyMakeBorder(inverted, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=255)
        
    #     # Configuration:
    #     # --psm 10: Treat the image as a single character.
    #     # digits only whitelist
    #     config = r'--psm 10 --oem 3 -c tessedit_char_whitelist=123456789'
        
    #     try:
    #         text = pytesseract.image_to_string(padded, config=config).strip()
    #         if text.isdigit():
    #             return int(text)
    #     except Exception:
    #         pass # OCR failed
            
    #     return 0

    # def ocr_single_digit(self, digit_img: np.ndarray) -> int:
    #     """
    #     Strict single-digit OCR.
    #     """
    #     if digit_img is None:
    #         return 0
            
    #     # Tesseract expects Black text on White bg
    #     inverted = cv2.bitwise_not(digit_img)
        
    #     # Add border
    #     padded = cv2.copyMakeBorder(inverted, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=255)
        
    #     # Config: PSM 10 (Single Char) + Whitelist
    #     config = r'--psm 10 --oem 3 -c tessedit_char_whitelist=123456789'
        
    #     try:
    #         text = pytesseract.image_to_string(padded, config=config).strip()
            
    #         # Strict Filtering
    #         if len(text) > 0:
    #             # If "161", take the middle one? No, trust the first valid digit
    #             # But with our masking logic, "161" is physically impossible.
    #             for char in text:
    #                 if char.isdigit() and char != '0':
    #                     return int(char)
                        
    #     except Exception:
    #         pass
            
    #     return 0
    
    # ------------------------------------------------
    # Step 5: Clean Cell & Isolate Digit (Robust)
    # ------------------------------------------------
    # def extract_digit_image(self, cell_img: np.ndarray) -> Optional[np.ndarray]:
    #     """
    #     Refined extraction:
    #     1. Adaptive Threshold
    #     2. Masking (Remove borders)
    #     3. Center Blob Selection
    #     4. Return the raw mask on black background
    #     """
    #     # 1. Preprocess
    #     if len(cell_img.shape) == 3:
    #         gray = cv2.cvtColor(cell_img, cv2.COLOR_BGR2GRAY)
    #     else:
    #         gray = cell_img.copy()
            
    #     h, w = gray.shape
        
    #     # 2. Thresholding (Invert so text is white)
    #     blur = cv2.GaussianBlur(gray, (3, 3), 0)
    #     thresh = cv2.adaptiveThreshold(blur, 255, 
    #                                   cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    #                                   cv2.THRESH_BINARY_INV, 11, 2)

    #     # 3. Clear Borders (Crucial for "161" error)
    #     # Kill top/bottom 15% and left/right 15% to be safe
    #     margin_x = int(w * 0.05)
    #     margin_y = int(h * 0.05)
        
    #     cv2.rectangle(thresh, (0, 0), (w, margin_y), 0, -1)        
    #     cv2.rectangle(thresh, (0, h-margin_y), (w, h), 0, -1)      
    #     cv2.rectangle(thresh, (0, 0), (margin_x, h), 0, -1)        
    #     cv2.rectangle(thresh, (w-margin_x, 0), (w, h), 0, -1)      

    #     # 4. Find Best Blob
    #     contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
    #     if not contours: return None

    #     center_x, center_y = w // 2, h // 2
    #     best_cnt = None
    #     best_score = 0
        
    #     for cnt in contours:
    #         area = cv2.contourArea(cnt)
    #         if area < 30: continue 
            
    #         x, y, bw, bh = cv2.boundingRect(cnt)
    #         # Aspect ratio check (1s are thin, others are squarish)
    #         aspect = bh / float(bw)
            
    #         # Distance score
    #         blob_cx = x + bw / 2
    #         blob_cy = y + bh / 2
    #         dist = np.sqrt((blob_cx - center_x)**2 + (blob_cy - center_y)**2)
            
    #         score = area / (dist + 1)
            
    #         if score > best_score:
    #             best_score = score
    #             best_cnt = cnt
        
    #     if best_cnt is None: return None

    #     # 5. Draw Pure Digit on Black Canvas
    #     mask = np.zeros_like(thresh)
    #     cv2.drawContours(mask, [best_cnt], -1, 255, -1)
        
    #     # Crop to the digit
    #     x, y, bw, bh = cv2.boundingRect(best_cnt)
    #     digit_crop = mask[y:y+bh, x:x+bw]
        
    #     return digit_crop # Return the cropped digit blob

    # def extract_digit_image(self, cell_img: np.ndarray) -> Optional[np.ndarray]:
    #     """
    #     ROBUST CLEANING:
    #     1. Aggressive Border Removal (Masking).
    #     2. Center-weighted blob selection (Finds the digit, ignores noise).
    #     3. Returns the clean digit on a black background.
    #     """
    #     if len(cell_img.shape) == 3:
    #         gray = cv2.cvtColor(cell_img, cv2.COLOR_BGR2GRAY)
    #     else:
    #         gray = cell_img.copy()
            
    #     h, w = gray.shape
        
    #     # 1. Adaptive Threshold
    #     # increased blockSize to 15 to handle thicker fonts/shadows better
    #     blur = cv2.GaussianBlur(gray, (3, 3), 0)
    #     thresh = cv2.adaptiveThreshold(blur, 255, 
    #                                   cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    #                                   cv2.THRESH_BINARY_INV, 15, 3)

    #     # 2. Find Contours
    #     contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    #     if not contours: return None

    #     # 3. Score Contours to find the DIGIT (Center + Size)
    #     center_x, center_y = w // 2, h // 2
    #     best_cnt = None
    #     best_score = 0
        
    #     for cnt in contours:
    #         area = cv2.contourArea(cnt)
    #         if area < 30: continue # Ignore specks
            
    #         x, y, bw, bh = cv2.boundingRect(cnt)
            
    #         # Score: High Area, Low Distance from Center
    #         blob_cx = x + bw / 2
    #         blob_cy = y + bh / 2
    #         dist = np.sqrt((blob_cx - center_x)**2 + (blob_cy - center_y)**2)
            
    #         score = area / (dist + 1.0)
            
    #         if score > best_score:
    #             best_score = score
    #             best_cnt = cnt
        
    #     if best_cnt is None: return None

    #     # 4. Create Mask (The "161" Fix)
    #     # We draw ONLY the best digit. All other blobs (borders) vanish.
    #     mask = np.zeros_like(thresh)
    #     cv2.drawContours(mask, [best_cnt], -1, 255, -1)
        
    #     # 5. Crop to the digit
    #     x, y, bw, bh = cv2.boundingRect(best_cnt)
    #     digit_crop = mask[y:y+bh, x:x+bw]
        
    #     return digit_crop

    def extract_digit_image(self, cell_img: np.ndarray) -> Optional[np.ndarray]:
        """Clean and isolate digit from cell."""
        if len(cell_img.shape) == 3:
            gray = cv2.cvtColor(cell_img, cv2.COLOR_BGR2GRAY)
        else:
            gray = cell_img.copy()
            
        h, w = gray.shape
        
        # Threshold
        blur = cv2.GaussianBlur(gray, (3, 3), 0)
        thresh = cv2.adaptiveThreshold(blur, 255, 
                                    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY_INV, 11, 2)

        # Kill borders
        margin_x = int(w * 0.10)
        margin_y = int(h * 0.10)
        cv2.rectangle(thresh, (0, 0), (w, margin_y), 0, -1)        
        cv2.rectangle(thresh, (0, h-margin_y), (w, h), 0, -1)      
        cv2.rectangle(thresh, (0, 0), (margin_x, h), 0, -1)        
        cv2.rectangle(thresh, (w-margin_x, 0), (w, h), 0, -1)      

        # Find best blob
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours: 
            return None

        center_x, center_y = w // 2, h // 2
        best_cnt = None
        best_score = 0
        
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 15: 
                continue
            
            x, y, bw, bh = cv2.boundingRect(cnt)
            blob_cx = x + bw / 2
            blob_cy = y + bh / 2
            dist = np.sqrt((blob_cx - center_x)**2 + (blob_cy - center_y)**2)
            
            score = area / (dist + 1.0)
            
            if score > best_score:
                best_score = score
                best_cnt = cnt
        
        if best_cnt is None: 
            return None

        # Create clean mask
        mask = np.zeros_like(thresh)
        cv2.drawContours(mask, [best_cnt], -1, 255, -1)
        
        # Crop and center on canvas
        x, y, bw, bh = cv2.boundingRect(best_cnt)
        digit_crop = mask[y:y+bh, x:x+bw]
        
        canvas_size = 28
        canvas = np.zeros((canvas_size, canvas_size), dtype=np.uint8)
        
        pad = 4
        scale = (canvas_size - 2*pad) / max(bw, bh)
        new_w = int(bw * scale)
        new_h = int(bh * scale)
        if new_w <= 0 or new_h <= 0: 
            return None
        
        resized = cv2.resize(digit_crop, (new_w, new_h), interpolation=cv2.INTER_AREA)
        
        off_x = (canvas_size - new_w) // 2
        off_y = (canvas_size - new_h) // 2
        canvas[off_y:off_y+new_h, off_x:off_x+new_w] = resized
        
        return canvas

    def ocr_single_digit(self, digit_crop: np.ndarray) -> int:
        """OCR with multiple preprocessing attempts."""
        if digit_crop is None: 
            return 0
        
        def prepare_img(img):
            h, w = img.shape
            canvas = np.zeros((32, 32), dtype=np.uint8)
            if h > 28 or w > 28:
                scale = 28 / max(h, w)
                img = cv2.resize(img, (int(w*scale), int(h*scale)))
            
            h, w = img.shape
            off_y = (32 - h) // 2
            off_x = (32 - w) // 2
            canvas[off_y:off_y+h, off_x:off_x+w] = img
            return canvas

        variations = []
        base = prepare_img(digit_crop)
        variations.append(base)
        
        kernel = np.ones((2,2), np.uint8)
        variations.append(cv2.erode(base, kernel, iterations=1))
        variations.append(cv2.dilate(base, kernel, iterations=1))

        config = r'--psm 10 --oem 3 -c tessedit_char_whitelist=123456789'
        
        for img in variations:
            inverted = cv2.bitwise_not(img)
            final = cv2.copyMakeBorder(inverted, 5, 5, 5, 5, cv2.BORDER_CONSTANT, value=255)
            
            try:
                text = pytesseract.image_to_string(final, config=config).strip()
                if len(text) == 1 and text.isdigit() and text != '0':
                    return int(text)
            except:
                pass
        
        return 0

    def extract_cells_smart(self, output_size=450):
        """
        SIMPLE AND RELIABLE: Just divide the warped image into 9x9 equal cells.
        Assumes the warp gave us a reasonably square grid.
        """
        warped = self.extract_and_warp_grid(output_size)
        
        if len(warped.shape) == 2:
            debug_view = cv2.cvtColor(warped, cv2.COLOR_GRAY2BGR)
        else:
            debug_view = warped.copy()

        # Simply divide into 9x9 grid
        cell_size = output_size / 9.0
        
        cells = []
        for r in range(9):
            row_cells = []
            
            y1 = int(r * cell_size)
            y2 = int((r + 1) * cell_size)
            
            # Debug: draw horizontal line
            cv2.line(debug_view, (0, y1), (output_size, y1), (0, 0, 255), 1)
            
            for c in range(9):
                x1 = int(c * cell_size)
                x2 = int((c + 1) * cell_size)
                
                # Debug: draw vertical line (only on first row)
                if r == 0:
                    cv2.line(debug_view, (x1, 0), (x1, output_size), (255, 0, 0), 1)
                
                # Add 10% margin to exclude grid lines
                margin = int(cell_size * 0.10)
                
                crop_y1 = y1 + margin
                crop_y2 = y2 - margin
                crop_x1 = x1 + margin
                crop_x2 = x2 - margin
                
                cell = warped[crop_y1:crop_y2, crop_x1:crop_x2]
                
                if cell.shape[0] < 5 or cell.shape[1] < 5:
                    cell = np.zeros((32, 32, 3), dtype=np.uint8)
                    
                row_cells.append(cell)
            cells.append(row_cells)
        
        # Draw last lines
        cv2.line(debug_view, (0, output_size-1), (output_size, output_size-1), (0, 0, 255), 1)
        cv2.line(debug_view, (output_size-1, 0), (output_size-1, output_size), (255, 0, 0), 1)
        
        os.makedirs("ocr-debug-cells", exist_ok=True)
        cv2.imwrite("ocr-debug-cells/debug_smart_slicing.jpg", debug_view)
        print("  ✓ Saved slicing visualization")
        
        return cells
    # -----------------------------------------
    # Step 6: Multi-Pass OCR
    # -----------------------------------------
    # def ocr_single_digit(self, digit_crop: np.ndarray) -> int:
    #     """
    #     Try 3 different preprocessing styles to get a valid digit.
    #     """
    #     if digit_crop is None: return 0
        
    #     # Prepare 3 variations for Tesseract
    #     variations = []
        
    #     # Shared resize logic
    #     def make_canvas(img):
    #         h, w = img.shape
    #         canvas = np.zeros((28, 28), dtype=np.uint8)
    #         pad = 4
    #         target_dim = 28 - (2 * pad)
    #         scale = target_dim / max(h, w)
    #         new_w, new_h = int(w * scale), int(h * scale)
    #         if new_w <= 0 or new_h <= 0: return canvas
    #         resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    #         off_x = (28 - new_w) // 2
    #         off_y = (28 - new_h) // 2
    #         canvas[off_y:off_y+new_h, off_x:off_x+new_w] = resized
    #         return canvas

    #     # Var 1: Normal
    #     v1 = make_canvas(digit_crop)
    #     variations.append(v1)
        
    #     # Var 2: Eroded (Thinner) - Helps if digit is blobby like your '6'
    #     kernel = np.ones((2,2), np.uint8)
    #     eroded = cv2.erode(digit_crop, kernel, iterations=1)
    #     v2 = make_canvas(eroded)
    #     variations.append(v2)
        
    #     # Var 3: Dilated (Thicker) - Helps if digit is broken
    #     dilated = cv2.dilate(digit_crop, kernel, iterations=1)
    #     v3 = make_canvas(dilated)
    #     variations.append(v3)
        
    #     # Try OCR on each variation
    #     config = r'--psm 10 --oem 3 -c tessedit_char_whitelist=123456789'
        
    #     for i, img in enumerate(variations):
    #         # Invert for Tesseract (Black Text on White BG)
    #         inverted = cv2.bitwise_not(img)
    #         padded = cv2.copyMakeBorder(inverted, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=255)
            
    #         try:
    #             text = pytesseract.image_to_string(padded, config=config).strip()
    #             # If we get a valid Sudoku number, trust it immediately
    #             if len(text) == 1 and text.isdigit() and text != '0':
    #                 return int(text)
    #         except:
    #             continue
                
    #     return 0 # Failed all attempts

    def ocr_single_digit(self, digit_crop: np.ndarray) -> int:
        """Multi-pass OCR strategy."""
        if digit_crop is None: return 0
        
        # Helper to format for Tesseract (Center in 28x28 box)
        def prepare_img(img):
            h, w = img.shape
            canvas = np.zeros((32, 32), dtype=np.uint8) # Slightly larger canvas
            if h > 28 or w > 28: # Scale down if too big
                scale = 28 / max(h, w)
                img = cv2.resize(img, (int(w*scale), int(h*scale)))
            
            h, w = img.shape
            off_y = (32 - h) // 2
            off_x = (32 - w) // 2
            canvas[off_y:off_y+h, off_x:off_x+w] = img
            return canvas

        # Create Variations
        variations = []
        base = prepare_img(digit_crop)
        variations.append(base) # 1. Normal
        
        # 2. Eroded (Fixes blobby 6/8/9)
        kernel = np.ones((2,2), np.uint8)
        variations.append(cv2.erode(base, kernel, iterations=1))
        
        # 3. Dilated (Fixes broken lines)
        variations.append(cv2.dilate(base, kernel, iterations=1))

        # OCR Config
        config = r'--psm 10 --oem 3 -c tessedit_char_whitelist=123456789'
        
        for img in variations:
            # Tesseract needs Black Text / White BG
            inverted = cv2.bitwise_not(img)
            # Add generous border
            final = cv2.copyMakeBorder(inverted, 5, 5, 5, 5, cv2.BORDER_CONSTANT, value=255)
            
            try:
                text = pytesseract.image_to_string(final, config=config).strip()
                if len(text) == 1 and text.isdigit() and text != '0':
                    return int(text)
            except:
                pass
        
        return 0

    # -----------------------------------------
    # Step 7: Build Board (Orchestrator)
    # -----------------------------------------
    def recognize_board(self, cells: List[List[np.ndarray]]) -> List[List[int]]:
        """
        Iterates over the 9x9 grid, extracting and recognizing digits.
        """
        board = [[0 for _ in range(9)] for _ in range(9)]
        
        print("Starting OCR processing...")
        for r in range(9):
            row_str = ""
            for c in range(9):
                # 1. Clean and Isolate
                digit_blob = self.extract_digit_image(cells[r][c])
                
                # 2. Recognize
                if digit_blob is not None:
                    # Save debug image if needed
                    # cv2.imwrite(f"ocr-debug-cells/clean_r{r}_c{c}.jpg", digit_blob)
                    val = self.ocr_single_digit(digit_blob)
                    board[r][c] = val
                else:
                    board[r][c] = 0
                
                row_str += str(board[r][c]) if board[r][c] != 0 else "."
            print(f"  Row {r}: {row_str}")
            
        return board


# # def test_hybrid_detector(image_path: str):
#     print("\n" + "=" * 70)
#     print(" HYBRID REFINED DETECTOR")
#     print("=" * 70 + "\n")
    
#     try:
#         detector = HybridRefinedDetector(image_path)
#         corners = detector.find_sudoku_grid()
        
#         print("\n" + "=" * 70)
#         print("RESULTS")
#         print("=" * 70)
#         print(f"\nRotation: {detector.grid_rotation:.2f}°")
#         print(f"\nCorners:")
#         for i, corner in enumerate(corners):
#             print(f"  {i}: ({corner[0]:.1f}, {corner[1]:.1f})")
        
#         vis = detector.visualize_detection()
#         cv2.imwrite("ocr-debug-cells/detection_result.jpg", vis)
#         print(f"\n✓ Saved 'detection_result.jpg'")
        
#         warped = detector.extract_and_warp_grid(450)
#         cv2.imwrite("ocr-debug-cells/warped_grid.jpg", warped)
        
#         #cells = detector.extract_cells()
#         # To this:
#         print("\nExtracting cells using Smart Slicing...")
#         cells = detector.extract_cells_smart(450)
#         os.makedirs("cells", exist_ok=True)
        
#         for r in range(9):
#             for c in range(9):
#                 processed = detector.preprocess_for_ocr(cells[r][c])
#                 cv2.imwrite(f"cells/r{r}_c{c}.jpg", processed)
        
#         print(f"✓ Saved 'warped_grid.jpg' and 81 cells in 'cells/' folder")
        
#         print("\n" + "=" * 70)
#         print("✅ SUCCESS! Hybrid detection complete!")
#         print("=" * 70 + "\n")
        
#     except Exception as e:
#         print(f"\n❌ FAILED: {e}")
#         import traceback
#         traceback.print_exc()

def test_hybrid_detector(image_path: str):
    print("\n" + "=" * 70)
    print(" HYBRID REFINED DETECTOR")
    print("=" * 70 + "\n")
    
    try:
        # 1. Initialize
        detector = HybridRefinedDetector(image_path)
        
        # 2. Find Grid
        print("Finding Grid...")
        corners = detector.find_sudoku_grid()
        
        print("\n" + "=" * 70)
        print("GEOMETRY RESULTS")
        print("=" * 70)
        print(f"Rotation: {detector.grid_rotation:.2f}°")
        
        # 3. Save Visual Debug
        vis = detector.visualize_detection()
        cv2.imwrite("ocr-debug-cells/detection_result.jpg", vis)
        print(f"✓ Saved 'detection_result.jpg'")
        
        warped = detector.extract_and_warp_grid(450)
        cv2.imwrite("ocr-debug-cells/warped_grid.jpg", warped)
        
        # 4. Extract Cells (Smart Slicing)
        print("\n" + "=" * 70)
        print("CELL EXTRACTION")
        print("=" * 70)
        print("Extracting cells using Smart Slicing...")
        cells = detector.extract_cells_smart(450)
        
        # 5. Run OCR (The new step!)
        print("\n" + "=" * 70)
        print("OCR & BOARD RECOGNITION")
        print("=" * 70)
        board = detector.recognize_board(cells)
        
        # 6. Print Final Board to Console
        print("\n--- FINAL DETECTED BOARD ---")
        for row in board:
            # Format nicely: [ 5 3 . | . 7 . | . . . ]
            r_str = " ".join([str(x) if x != 0 else "." for x in row])
            print(f"[ {r_str} ]")
            
        # 7. Save Debug Cells (What Tesseract actually saw)
        os.makedirs("cells", exist_ok=True)
        print(f"\nSaving clean digit images to 'cells/' folder...")
        
        for r in range(9):
            for c in range(9):
                # Use the same cleaning method OCR uses
                clean_digit = detector.extract_digit_image(cells[r][c])
                
                if clean_digit is not None:
                    # Save the clean digit (white on black)
                    cv2.imwrite(f"cells/r{r}_c{c}_val{board[r][c]}.jpg", clean_digit)
                else:
                    # Save the raw cell for empty ones, just to see
                    # cv2.imwrite(f"cells/r{r}_c{c}_empty.jpg", cells[r][c])
                    pass

        print("\n" + "=" * 70)
        print("✅ SUCCESS! Pipeline complete.")
        print("=" * 70 + "\n")
        
    except Exception as e:
        print(f"\n❌ FAILED: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    # Update this path to point to your specific test image
    #image_path = "/Users/harikorivi/Documents/GitHub/Suduko/src/resources/test_image.png" 
    image_path = "/Users/harikorivi/Documents/GitHub/Suduko/uploads/1000730064.jpg"
    #image_path = "/Users/harikorivi/Documents/GitHub/Suduko/sudoku_ocr/attempt/ocr-debug-cells/warped_grid_test.jpg"
    
    if os.path.exists(image_path):
        test_hybrid_detector(image_path)
    else:
        # Fallback for testing if specific file not found
        print(f"File {image_path} not found. Please check the path.")