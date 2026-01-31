import cv2
import numpy as np
from typing import List, Tuple, Optional, Dict
import os

class RotationAwareSudokuDetector:
    """
    ROTATION-AWARE SUDOKU DETECTOR
    
    Handles tilted/rotated grids by:
    1. Detecting the actual grid rotation angle
    2. Finding lines in the rotated coordinate system
    3. Calculating corners that follow actual grid orientation
    4. Warping to straighten the grid
    
    This fixes the issue where slanted grids get incorrect line detection.
    """
    
    def __init__(self, image_path: str):
        self.image = cv2.imread(image_path)
        if self.image is None:
            raise ValueError(f"Could not load image from {image_path}")
        self.gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
        self.hsv = cv2.cvtColor(self.image, cv2.COLOR_BGR2HSV)
        
        # Detection results
        self.coarse_region = None
        self.grid_rotation = 0  # Detected rotation angle
        self.thick_h_lines = []  # In rotated space
        self.thick_v_lines = []  # In rotated space
        self.grid_corners = None
    
    # # def find_sudoku_grid(self) -> np.ndarray:
    #     """
    #     Main detection with rotation awareness.
    #     """
    #     print("=" * 70)
    #     print("STAGE 1: COARSE DETECTION (Find Grid Region)")
    #     print("=" * 70)
        
    #     # Stage 1: Find approximate grid region
    #     self.coarse_region = self._stage1_find_grid_region()
    #     print(f"✓ Grid region found: x={self.coarse_region['x']}, y={self.coarse_region['y']}")
        
    #     print("\n" + "=" * 70)
    #     print("STAGE 2: ROTATION DETECTION")
    #     print("=" * 70)
        
    #     # Stage 2: Detect grid rotation
    #     self.grid_rotation = self._detect_grid_rotation()
    #     print(f"✓ Grid rotation detected: {self.grid_rotation:.2f}°")
        
    #     print("\n" + "=" * 70)
    #     print("STAGE 3: THICK LINE DETECTION (Rotation-Aware)")
    #     print("=" * 70)
        
    #     # Stage 3: Find thick lines considering rotation
    #     corners = self._find_thick_lines_with_rotation()
    #     print(f"✓ Thick lines found")
    #     print(f"  Horizontal lines: {len(self.thick_h_lines)}")
    #     print(f"  Vertical lines: {len(self.thick_v_lines)}")
        
    #     self.grid_corners = corners
    #     return corners
    

    def find_sudoku_grid(self) -> np.ndarray:
        """
        Main detection with automatic fallback.
        """
        print("=" * 70)
        print("STAGE 1: COARSE DETECTION")
        print("=" * 70)
        self.coarse_region = self._stage1_find_grid_region()
        print(f"✓ Found region")

        print("\n" + "=" * 70)
        print("STAGE 2: ROTATION DETECTION")
        print("=" * 70)
        
        # Try to detect, but force 0 if it looks crazy
        detected_angle = self._detect_grid_rotation()
        
        # Sanity check: If angle is too extreme, force 0
        if abs(detected_angle) > 25:
            print(f"⚠ Detected angle {detected_angle:.2f}° is suspicious. Ignoring it.")
            self.grid_rotation = 0.0
        else:
            self.grid_rotation = detected_angle
            print(f"✓ Accepted rotation: {self.grid_rotation:.2f}°")

        print("\n" + "=" * 70)
        print("STAGE 3: LINE DETECTION")
        print("=" * 70)

        try:
            # ATTEMPT 1: Use the detected rotation
            corners = self._find_thick_lines_with_rotation()
            self.grid_corners = corners
            return corners
            
        except ValueError as e:
            print(f"⚠ Rotation-aware detection failed: {e}")
            
            if abs(self.grid_rotation) > 0.1:
                print("↺ RETRYING with 0° rotation (Standard Mode)...")
                self.grid_rotation = 0.0
                try:
                    corners = self._find_thick_lines_with_rotation()
                    self.grid_corners = corners
                    print("✓ Success on retry!")
                    return corners
                except ValueError as e2:
                    raise ValueError(f"Failed even with 0° rotation: {e2}")
            else:
                raise e
    
    def _stage1_find_grid_region(self) -> Dict:
        """
        STAGE 1: Find approximate grid region (same as before).
        """
        # Grayscale threshold
        _, thresh1 = cv2.threshold(self.gray, 120, 255, cv2.THRESH_BINARY)
        
        # HSV light region
        lower_light = np.array([0, 0, 140])
        upper_light = np.array([180, 60, 255])
        thresh2 = cv2.inRange(self.hsv, lower_light, upper_light)
        
        combined_mask = cv2.bitwise_and(thresh1, thresh2)
        
        # Morphological cleanup
        kernel = np.ones((7, 7), np.uint8)
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel, iterations=1)
        
        # Find contours
        contours, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL, 
                                       cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            raise ValueError("No grid region found")
        
        largest = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(largest)
        
        # Add margin
        margin = 10
        x = max(0, x - margin)
        y = max(0, y - margin)
        w = min(self.image.shape[1] - x, w + 2 * margin)
        h = min(self.image.shape[0] - y, h + 2 * margin)
        
        return {'x': x, 'y': y, 'width': w, 'height': h}
    
    # def _detect_grid_rotation(self) -> float:
    #     """
    #     STAGE 2: Detect the rotation angle of the grid.
        
    #     Strategy:
    #     1. Find all long lines in the grid region
    #     2. Cluster them by angle
    #     3. Dominant angle = grid rotation
    #     """
    #     # Extract ROI
    #     x, y = self.coarse_region['x'], self.coarse_region['y']
    #     w, h = self.coarse_region['width'], self.coarse_region['height']
    #     roi_gray = self.gray[y:y+h, x:x+w]
        
    #     # Edge detection
    #     edges = cv2.Canny(cv2.GaussianBlur(roi_gray, (5, 5), 0), 50, 150)
        
    #     # Detect lines
    #     lines = cv2.HoughLines(edges, rho=1, theta=np.pi/180, threshold=50)
        
    #     if lines is None or len(lines) == 0:
    #         print("  No lines found for rotation detection, assuming 0°")
    #         return 0.0
        
    #     # Extract angles (in degrees)
    #     angles = []
    #     for line in lines:
    #         rho, theta = line[0]
    #         angle_deg = np.degrees(theta)
            
    #         # Convert to -45° to 45° range (handle 0°/180° wrapping)
    #         if angle_deg > 135:
    #             angle_deg -= 180
    #         elif angle_deg < 45:
    #             pass
    #         else:
    #             angle_deg -= 90
            
    #         angles.append(angle_deg)
        
    #     # Find dominant angle using histogram
    #     angles = np.array(angles)
    #     hist, bins = np.histogram(angles, bins=90, range=(-45, 45))
        
    #     # Find peak
    #     peak_idx = np.argmax(hist)
    #     dominant_angle = (bins[peak_idx] + bins[peak_idx + 1]) / 2
        
    #     return dominant_angle
    

    def _detect_grid_rotation(self) -> float:
        """
        STAGE 2: Detect the rotation angle (Restricted to +/- 30 degrees).
        """
        # Extract ROI
        x, y = self.coarse_region['x'], self.coarse_region['y']
        w, h = self.coarse_region['width'], self.coarse_region['height']
        roi_gray = self.gray[y:y+h, x:x+w]
        
        # Edge detection
        edges = cv2.Canny(cv2.GaussianBlur(roi_gray, (5, 5), 0), 50, 150)
        
        # Use Probabilistic Hough to get segments (often cleaner for orientation)
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=50, 
                               minLineLength=w//4, maxLineGap=20)
        
        if lines is None:
            print("  No lines found for rotation, defaulting to 0°")
            return 0.0
        
        angles = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            # Calculate angle in degrees
            angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
            
            # Normalize to -90 to 90
            if angle > 90: angle -= 180
            if angle < -90: angle += 180
            
            # We assume the image is roughly upright. 
            # Filter out lines that are likely vertical grid lines (near +/- 90)
            # We only want to measure the deviation from horizontal (0)
            
            # If line is near 0 (+/- 30), it's a horizontal line -> use its angle
            if abs(angle) < 30:
                angles.append(angle)
            # If line is near 90 (+/- 30), it's a vertical line -> subtract 90 to get deviation
            elif abs(angle - 90) < 30:
                angles.append(angle - 90)
            elif abs(angle + 90) < 30:
                angles.append(angle + 90)
                
        if not angles:
            print("  No valid grid-aligned lines found, defaulting to 0°")
            return 0.0
            
        # Median is more robust to outliers than histogram peak for small samples
        median_angle = np.median(angles)
        print(f"  Raw detected rotation (median): {median_angle:.2f}°")
        return median_angle
    
    def _find_thick_lines_with_rotation(self) -> np.ndarray:
        """
        STAGE 3: Find thick border lines considering grid rotation.
        
        Strategy:
        1. Detect ALL lines
        2. Classify as "grid-horizontal" or "grid-vertical" based on rotation angle
        3. Find 2 thickest in each category
        4. Calculate corners
        """
        # Extract ROI
        x, y = self.coarse_region['x'], self.coarse_region['y']
        w, h = self.coarse_region['width'], self.coarse_region['height']
        roi_gray = self.gray[y:y+h, x:x+w]
        
        # Edge detection
        edges1 = cv2.Canny(cv2.GaussianBlur(roi_gray, (3, 3), 0), 30, 100)
        edges2 = cv2.Canny(cv2.GaussianBlur(roi_gray, (5, 5), 0), 50, 150)
        edges = cv2.bitwise_or(edges1, edges2)
        
        kernel = np.ones((2, 2), np.uint8)
        edges = cv2.dilate(edges, kernel, iterations=1)
        
        # Detect lines
        lines = cv2.HoughLinesP(edges, rho=1, theta=np.pi/180, threshold=50,
                                minLineLength=min(w, h) // 4, maxLineGap=20)
        
        if lines is None or len(lines) == 0:
            raise ValueError("No lines detected")
        
        # Expected angles for grid-aligned lines
        # Grid-horizontal = self.grid_rotation
        # Grid-vertical = self.grid_rotation + 90
        expected_h_angle = self.grid_rotation
        expected_v_angle = self.grid_rotation + 90
        
        # Normalize angles to 0-180 range
        expected_h_angle = expected_h_angle % 180
        expected_v_angle = expected_v_angle % 180
        
        h_lines = []  # Lines parallel to grid rows
        v_lines = []  # Lines parallel to grid columns
        
        angle_tolerance = 15  # degrees
        
        for line in lines:
            x1, y1, x2, y2 = line[0]
            
            # Calculate line angle
            line_angle = np.degrees(np.arctan2(y2 - y1, x2 - x1)) % 180
            length = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
            
            if length < min(w, h) / 5:
                continue
            
            # Check if line is grid-horizontal
            angle_diff_h = min(abs(line_angle - expected_h_angle),
                              180 - abs(line_angle - expected_h_angle))
            
            # Check if line is grid-vertical
            angle_diff_v = min(abs(line_angle - expected_v_angle),
                              180 - abs(line_angle - expected_v_angle))
            
            # Measure thickness
            thickness = self._measure_line_thickness(roi_gray, x1, y1, x2, y2)
            
            if angle_diff_h < angle_tolerance:
                # Grid-horizontal line
                # Project to perpendicular distance from origin
                pos = self._line_position(x1, y1, x2, y2, 'h', self.grid_rotation)
                h_lines.append((pos, thickness, length, (x1, y1, x2, y2)))
            
            elif angle_diff_v < angle_tolerance:
                # Grid-vertical line
                pos = self._line_position(x1, y1, x2, y2, 'v', self.grid_rotation)
                v_lines.append((pos, thickness, length, (x1, y1, x2, y2)))
        
        print(f"  Detected {len(h_lines)} grid-horizontal, {len(v_lines)} grid-vertical lines")
        
        # Find 2 thickest border lines
        thick_h = self._find_2_thick_borders(h_lines, w, h)
        thick_v = self._find_2_thick_borders(v_lines, w, h)
        
        # Store lines (convert back to image coordinates)
        self.thick_h_lines = thick_h
        self.thick_v_lines = thick_v
        
        # Calculate grid corners from the 4 thick border lines
        corners = self._calculate_corners_from_lines(thick_h, thick_v, x, y)
        
        return corners
    
    def _line_position(self, x1: int, y1: int, x2: int, y2: int,
                      line_type: str, rotation: float) -> float:
        """
        Calculate line position in rotated coordinate system.
        Returns the perpendicular distance from origin.
        """
        # Use midpoint
        mid_x = (x1 + x2) / 2
        mid_y = (y1 + y2) / 2
        
        if line_type == 'h':
            # For horizontal lines, return y-position in rotated space
            # Rotate point by -rotation angle
            rot_rad = -np.radians(rotation)
            rot_y = mid_x * np.sin(rot_rad) + mid_y * np.cos(rot_rad)
            return rot_y
        else:
            # For vertical lines, return x-position in rotated space
            rot_rad = -np.radians(rotation)
            rot_x = mid_x * np.cos(rot_rad) - mid_y * np.sin(rot_rad)
            return rot_x
    
    def _measure_line_thickness(self, gray_roi: np.ndarray,
                                x1: int, y1: int, x2: int, y2: int) -> float:
        """
        Measure line thickness by sampling perpendicular to line.
        """
        mid_x = int((x1 + x2) / 2)
        mid_y = int((y1 + y2) / 2)
        
        # Calculate perpendicular direction
        dx = x2 - x1
        dy = y2 - y1
        length = np.sqrt(dx**2 + dy**2)
        
        if length < 1:
            return 1.0
        
        # Perpendicular direction
        perp_dx = -dy / length
        perp_dy = dx / length
        
        # Sample along perpendicular
        search_range = 15
        thicknesses = []
        
        for dist in range(-search_range, search_range + 1):
            sample_x = int(mid_x + dist * perp_dx)
            sample_y = int(mid_y + dist * perp_dy)
            
            if 0 <= sample_x < gray_roi.shape[1] and 0 <= sample_y < gray_roi.shape[0]:
                if gray_roi[sample_y, sample_x] < 100:
                    thicknesses.append(1)
                else:
                    thicknesses.append(0)
        
        # Count consecutive dark pixels
        max_consecutive = 0
        current = 0
        for val in thicknesses:
            if val == 1:
                current += 1
                max_consecutive = max(max_consecutive, current)
            else:
                current = 0
        
        return max(1.0, float(max_consecutive))
    
    def _find_2_thick_borders(self, lines: List[Tuple], w: int, h: int) -> List[Tuple]:
        """
        Find 2 thickest border lines from candidates.
        Returns: [(pos, thickness, length, (x1,y1,x2,y2)), ...]
        """
        if len(lines) < 2:
            raise ValueError(f"Not enough lines: {len(lines)}")
        
        # Cluster by position
        clustered = self._cluster_lines(lines)
        
        if len(clustered) < 2:
            raise ValueError(f"Not enough distinct lines after clustering")
        
        # Sort by thickness
        clustered.sort(key=lambda x: x[1], reverse=True)
        
        # Find best pair that divides space into thirds
        dimension = max(w, h)
        best_pair = self._find_best_pair(clustered, dimension)
        
        return best_pair
    
    def _cluster_lines(self, lines: List[Tuple], threshold: float = 12) -> List[Tuple]:
        """Cluster nearby lines."""
        if not lines:
            return []
        
        sorted_lines = sorted(lines, key=lambda x: x[0])
        clusters = []
        current = [sorted_lines[0]]
        
        for line in sorted_lines[1:]:
            if line[0] - current[-1][0] <= threshold:
                current.append(line)
            else:
                # Average cluster
                avg_pos = np.mean([l[0] for l in current])
                max_thick = max([l[1] for l in current])
                max_len = max([l[2] for l in current])
                coords = current[0][3]  # Use first line's coordinates
                clusters.append((avg_pos, max_thick, max_len, coords))
                current = [line]
        
        # Last cluster
        avg_pos = np.mean([l[0] for l in current])
        max_thick = max([l[1] for l in current])
        max_len = max([l[2] for l in current])
        coords = current[0][3]
        clusters.append((avg_pos, max_thick, max_len, coords))
        
        return clusters
    
    def _find_best_pair(self, candidates: List[Tuple], dimension: int) -> List[Tuple]:
        """Find pair that best divides space into thirds."""
        expected_1 = dimension / 3
        expected_2 = 2 * dimension / 3
        
        best_score = float('inf')
        best_pair = None
        
        for i in range(len(candidates)):
            for j in range(i + 1, len(candidates)):
                pos1 = min(candidates[i][0], candidates[j][0])
                pos2 = max(candidates[i][0], candidates[j][0])
                
                score = abs(pos1 - expected_1) + abs(pos2 - expected_2)
                score -= (candidates[i][1] + candidates[j][1]) * 0.5
                
                if score < best_score:
                    best_score = score
                    best_pair = [candidates[i], candidates[j]]
        
        if best_pair is None:
            best_pair = [candidates[0], candidates[1]]
        
        return best_pair
    
    def _calculate_corners_from_lines(self, h_lines: List[Tuple], 
                                      v_lines: List[Tuple],
                                      offset_x: int, offset_y: int) -> np.ndarray:
        """
        Calculate grid corners from intersection of thick border lines.
        """
        if len(h_lines) < 2 or len(v_lines) < 2:
            raise ValueError("Need 2 horizontal and 2 vertical lines")
        
        # Get line equations for each thick line
        h1_coords = h_lines[0][3]
        h2_coords = h_lines[1][3]
        v1_coords = v_lines[0][3]
        v2_coords = v_lines[1][3]
        
        # Calculate positions in rotated space
        h1_pos = h_lines[0][0]
        h2_pos = h_lines[1][0]
        v1_pos = v_lines[0][0]
        v2_pos = v_lines[1][0]
        
        # Calculate spacing
        h_spacing = abs(h2_pos - h1_pos) / 3
        v_spacing = abs(v2_pos - v1_pos) / 3
        
        # Extend to grid boundaries
        h_top = min(h1_pos, h2_pos) - 3 * h_spacing
        h_bottom = max(h1_pos, h2_pos) + 3 * h_spacing
        v_left = min(v1_pos, v2_pos) - 3 * v_spacing
        v_right = max(v1_pos, v2_pos) + 3 * v_spacing
        
        # Convert back to image coordinates
        rot_rad = np.radians(self.grid_rotation)
        
        corners = []
        for v_pos, h_pos in [(v_left, h_top), (v_right, h_top),
                             (v_right, h_bottom), (v_left, h_bottom)]:
            # Rotate back
            x = v_pos * np.cos(rot_rad) - h_pos * np.sin(rot_rad)
            y = v_pos * np.sin(rot_rad) + h_pos * np.cos(rot_rad)
            corners.append([x + offset_x, y + offset_y])
        
        corners = np.array(corners, dtype=np.float32)
        
        # Constrain to coarse region
        x, y = self.coarse_region['x'], self.coarse_region['y']
        w, h = self.coarse_region['width'], self.coarse_region['height']
        
        corners[:, 0] = np.clip(corners[:, 0], x, x + w)
        corners[:, 1] = np.clip(corners[:, 1], y, y + h)
        
        return corners
    
    # def visualize_detection(self) -> np.ndarray:
    #     """Visualize detection with rotation info."""
    #     vis = self.image.copy()
    #     h, w = vis.shape[:2]
        
    #     # Draw coarse region
    #     if self.coarse_region:
    #         x, y = self.coarse_region['x'], self.coarse_region['y']
    #         w1, h1 = self.coarse_region['width'], self.coarse_region['height']
    #         cv2.rectangle(vis, (x, y), (x + w1, y + h1), (255, 255, 0), 2)
        
    #     # Draw thick lines (in their actual orientation)
    #     for line_info in self.thick_h_lines:
    #         if len(line_info) >= 4:
    #             x1, y1, x2, y2 = line_info[3]
    #             x1 += self.coarse_region['x']
    #             y1 += self.coarse_region['y']
    #             x2 += self.coarse_region['x']
    #             y2 += self.coarse_region['y']
    #             # Extend line across image
    #             cv2.line(vis, (0, int((y1+y2)/2)), (w, int((y1+y2)/2)), (0, 0, 255), 3)
        
    #     for line_info in self.thick_v_lines:
    #         if len(line_info) >= 4:
    #             x1, y1, x2, y2 = line_info[3]
    #             x1 += self.coarse_region['x']
    #             y1 += self.coarse_region['y']
    #             x2 += self.coarse_region['x']
    #             y2 += self.coarse_region['y']
    #             cv2.line(vis, (int((x1+x2)/2), 0), (int((x1+x2)/2), h), (255, 0, 0), 3)
        
    #     # Draw final grid
    #     if self.grid_corners is not None:
    #         pts = self.grid_corners.astype(np.int32).reshape((-1, 1, 2))
    #         cv2.polylines(vis, [pts], True, (0, 255, 0), 4)
            
    #         colors = [(0, 255, 0), (0, 255, 255), (0, 0, 255), (255, 0, 0)]
    #         for i, (corner, color) in enumerate(zip(self.grid_corners, colors)):
    #             pt = tuple(corner.astype(int))
    #             cv2.circle(vis, pt, 12, color, -1)
    #             cv2.circle(vis, pt, 14, (255, 255, 255), 2)
        
    #     # Add rotation info
    #     cv2.putText(vis, f"Rotation: {self.grid_rotation:.1f} deg", (10, 30),
    #                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
    #     return vis
    # def visualize_detection(self) -> np.ndarray:
    #     vis = self.image.copy()
    #     h_img, w_img = vis.shape[:2]
        
    #     # Calculate slope from rotation
    #     rot_rad = np.radians(self.grid_rotation)
        
    #     # Draw Thick Horizontal Lines (projected with slope)
    #     for line_info in self.thick_h_lines:
    #         # line_info[0] is the perpendicular distance from center in rotated space
    #         # We need to project this back to x,y space
    #         rho = line_info[0] # distance
    #         theta = rot_rad    # angle normal to the line (approx)
            
    #         # Standard Hough transform conversion to points
    #         a = np.cos(theta) # This might need adjustment based on your coordinate system definition
    #         b = np.sin(theta)
    #         x0 = a * rho # This assumes rho is from top-left origin, verify your _line_position logic
            
    #         # EASIER WAY: Just draw the segment detected by HoughLinesP
    #         x1, y1, x2, y2 = line_info[3]
            
    #         # Extend the line across the image
    #         # Slope m = (y2-y1)/(x2-x1)
    #         if x2 != x1:
    #             m = (y2 - y1) / (x2 - x1)
    #             b = y1 - m * x1
    #             # Draw from x=0 to x=w
    #             cv2.line(vis, (0, int(b)), (w_img, int(m*w_img + b)), (0, 0, 255), 3)

    #     # Do the same for vertical lines...
    #     return vis

        # ---------------------------------------------------------
    # FIX 1: CORRECT VISUALIZATION (Don't flatten the lines)
    # ---------------------------------------------------------
    def visualize_detection(self) -> np.ndarray:
        vis = self.image.copy()
        h_img, w_img = vis.shape[:2]
        
        # Draw Thick Horizontal Lines (projected correctly)
        for line_info in self.thick_h_lines:
            # line_info[3] contains (x1, y1, x2, y2) of the detected segment
            x1, y1, x2, y2 = line_info[3]
            
            # Calculate slope (m) and intercept (b)
            if x2 != x1:
                m = (y2 - y1) / (x2 - x1)
                b = y1 - m * x1
                # Draw extended line across the image
                y_start = int(m * 0 + b)
                y_end = int(m * w_img + b)
                cv2.line(vis, (0, y_start), (w_img, y_end), (0, 0, 255), 3)
            else:
                # Perfectly vertical case (rare for horizontal lines)
                cv2.line(vis, (x1, 0), (x1, h_img), (0, 0, 255), 3)

            # Draw Thick Vertical Lines
            for line_info in self.thick_v_lines:
                x1, y1, x2, y2 = line_info[3]
                if x2 != x1:
                    m = (y2 - y1) / (x2 - x1)
                    b = y1 - m * x1
                    # Extend vertical line (calculate x for y=0 and y=h)
                    # y = mx + b  ->  x = (y - b) / m
                    if m != 0:
                        x_top = int((0 - b) / m)
                        x_bot = int((h_img - b) / m)
                        cv2.line(vis, (x_top, 0), (x_bot, h_img), (255, 0, 0), 3)
                else:
                    cv2.line(vis, (x1, 0), (x1, h_img), (255, 0, 0), 3)
                
            # ... draw corners as before ...
            return vis
    
    def extract_and_warp_grid(self, output_size: int = 450) -> np.ndarray:
        """Extract and warp grid."""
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
    
    def extract_cells(self, grid_size: int = 450) -> List[List[np.ndarray]]:
        """Extract all 81 cells."""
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
        """Preprocess cell for OCR."""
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


def test_rotation_aware_detector(image_path: str):
    """Test rotation-aware detector."""
    print("\n" + "=" * 70)
    print(" ROTATION-AWARE SUDOKU DETECTOR")
    print("=" * 70 + "\n")
    
    try:
        detector = RotationAwareSudokuDetector(image_path)
        corners = detector.find_sudoku_grid()
        
        print("\n" + "=" * 70)
        print("FINAL RESULTS")
        print("=" * 70)
        print(f"\nGrid rotation: {detector.grid_rotation:.2f}°")
        print(f"\nGrid corners:")
        for i, corner in enumerate(corners):
            print(f"  Corner {i}: ({corner[0]:.1f}, {corner[1]:.1f})")
        
        vis = detector.visualize_detection()
        cv2.imwrite("detection_result.jpg", vis)
        print(f"\n✓ Saved 'ocr-debug-cells/detection_result.jpg'")
        
        warped = detector.extract_and_warp_grid(450)
        cv2.imwrite("ocr-debug-cells/warped_grid.jpg", warped)
        
        cells = detector.extract_cells()
        os.makedirs("cells", exist_ok=True)
        
        for r in range(9):
            for c in range(9):
                processed = detector.preprocess_for_ocr(cells[r][c])
                cv2.imwrite(f"cells/r{r}_c{c}.jpg", processed)
        
        print(f"✓ Saved 'warped_grid.jpg' and 81 cells")
        
        print("\n" + "=" * 70)
        print("✅ SUCCESS! Rotation-aware detection complete!")
        print("=" * 70 + "\n")
        
    except Exception as e:
        print(f"\n❌ FAILED: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    #test_rotation_aware_detector("/Users/harikorivi/Documents/GitHub/Suduko/src/resources/test_image.png")
    test_rotation_aware_detector("/Users/harikorivi/Documents/GitHub/Suduko/uploads/1000730064.jpg")