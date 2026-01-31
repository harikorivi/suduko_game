import cv2
import numpy as np
from typing import List, Tuple, Optional, Dict
import os

class RefinedRotationDetector:
    """
    REFINED ROTATION-ALIGNED SUDOKU DETECTOR
    
    Key improvements:
    1. Uses pre-calculated rotation angle to search for slanted lines
    2. Finds exactly 2 horizontal + 2 vertical thick internal dividers
    3. Extrapolates outer corners from internal lines (not edge detection)
    4. Guarantees mathematical alignment with detected rotation
    """
    
    def __init__(self, image_path: str):
        self.image = cv2.imread(image_path)
        if self.image is None:
            raise ValueError(f"Could not load image from {image_path}")
        self.gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
        self.hsv = cv2.cvtColor(self.image, cv2.COLOR_BGR2HSV)
        
        self.coarse_region = None
        self.grid_rotation = 0.0
        self.internal_h_lines = []  # 2 horizontal dividers
        self.internal_v_lines = []  # 2 vertical dividers
        self.grid_corners = None
    
    def find_sudoku_grid(self) -> np.ndarray:
        """Main detection pipeline."""
        print("=" * 70)
        print("STAGE 1: FIND GRID REGION")
        print("=" * 70)
        self.coarse_region = self._find_grid_region()
        print(f"✓ Region: {self.coarse_region}")
        
        print("\n" + "=" * 70)
        print("STAGE 2: DETECT GRID ROTATION")
        print("=" * 70)
        self.grid_rotation = self._detect_rotation()
        print(f"✓ Rotation: {self.grid_rotation:.2f}°")
        
        print("\n" + "=" * 70)
        print("STAGE 3: FIND INTERNAL DIVIDING LINES")
        print("=" * 70)
        self._find_internal_dividers()
        print(f"✓ Found {len(self.internal_h_lines)} horizontal, {len(self.internal_v_lines)} vertical dividers")
        
        print("\n" + "=" * 70)
        print("STAGE 4: EXTRAPOLATE GRID CORNERS")
        print("=" * 70)
        self.grid_corners = self._extrapolate_corners()
        print(f"✓ Corners calculated")
        
        return self.grid_corners
    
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
            print("  No lines found, defaulting to 0°")
            return 0.0
        
        angles = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
            
            # Normalize to -90 to 90
            if angle > 90: angle -= 180
            if angle < -90: angle += 180
            
            # Only use lines that are roughly grid-aligned
            if abs(angle) < 30:
                angles.append(angle)
            elif abs(angle - 90) < 30:
                angles.append(angle - 90)
            elif abs(angle + 90) < 30:
                angles.append(angle + 90)
        
        if not angles:
            return 0.0
        
        median_angle = np.median(angles)
        
        # Sanity check
        if abs(median_angle) > 25:
            print(f"  Warning: Angle {median_angle:.2f}° seems extreme, using 0°")
            return 0.0
        
        return median_angle
    
    def _find_internal_dividers(self):
        """
        Stage 3: Find the 2+2 internal thick dividing lines.
        
        KEY CHANGE: Search for lines at rotation angle ± tolerance,
        not at 0/90 degrees.
        """
        x, y = self.coarse_region['x'], self.coarse_region['y']
        w, h = self.coarse_region['width'], self.coarse_region['height']
        roi_gray = self.gray[y:y+h, x:x+w]
        
        # Multi-scale edge detection
        edges1 = cv2.Canny(cv2.GaussianBlur(roi_gray, (3, 3), 0), 30, 100)
        edges2 = cv2.Canny(cv2.GaussianBlur(roi_gray, (5, 5), 0), 50, 150)
        edges = cv2.bitwise_or(edges1, edges2)
        
        kernel = np.ones((2, 2), np.uint8)
        edges = cv2.dilate(edges, kernel, iterations=1)
        
        # Detect line segments
        lines = cv2.HoughLinesP(edges, rho=1, theta=np.pi/180, threshold=50,
                                minLineLength=min(w, h) // 4, maxLineGap=20)
        
        if lines is None or len(lines) == 0:
            raise ValueError("No lines detected")
        
        # Expected angles (in degrees)
        expected_h_angle = self.grid_rotation  # Horizontal lines follow rotation
        expected_v_angle = self.grid_rotation + 90  # Vertical are perpendicular
        
        # Normalize to -90 to 90 range for comparison
        def normalize_angle(a):
            while a > 90: a -= 180
            while a < -90: a += 180
            return a
        
        expected_h_angle = normalize_angle(expected_h_angle)
        expected_v_angle = normalize_angle(expected_v_angle)
        
        h_candidates = []
        v_candidates = []
        angle_tolerance = 15  # degrees
        
        for line in lines:
            x1, y1, x2, y2 = line[0]
            
            # Calculate line angle
            line_angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
            line_angle = normalize_angle(line_angle)
            
            length = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
            if length < min(w, h) / 5:
                continue
            
            # Check alignment with expected angles
            angle_diff_h = abs(line_angle - expected_h_angle)
            angle_diff_v = abs(line_angle - expected_v_angle)
            
            # Handle angle wrapping
            if angle_diff_h > 90: angle_diff_h = 180 - angle_diff_h
            if angle_diff_v > 90: angle_diff_v = 180 - angle_diff_v
            
            thickness = self._measure_thickness(roi_gray, x1, y1, x2, y2)
            
            if angle_diff_h < angle_tolerance:
                # Grid-horizontal line
                h_candidates.append({
                    'coords': (x1, y1, x2, y2),
                    'thickness': thickness,
                    'length': length,
                    'angle': line_angle
                })
            elif angle_diff_v < angle_tolerance:
                # Grid-vertical line
                v_candidates.append({
                    'coords': (x1, y1, x2, y2),
                    'thickness': thickness,
                    'length': length,
                    'angle': line_angle
                })
        
        print(f"  Found {len(h_candidates)} horizontal candidates, {len(v_candidates)} vertical candidates")
        
        # Select the 2 best internal dividers
        self.internal_h_lines = self._select_2_dividers(h_candidates, 'horizontal', w, h)
        self.internal_v_lines = self._select_2_dividers(v_candidates, 'vertical', w, h)
    
    def _measure_thickness(self, gray_roi: np.ndarray,
                          x1: int, y1: int, x2: int, y2: int) -> float:
        """Measure line thickness perpendicular to line direction."""
        mid_x = int((x1 + x2) / 2)
        mid_y = int((y1 + y2) / 2)
        
        dx = x2 - x1
        dy = y2 - y1
        length = np.sqrt(dx**2 + dy**2)
        
        if length < 1:
            return 1.0
        
        # Perpendicular direction
        perp_dx = -dy / length
        perp_dy = dx / length
        
        # Sample perpendicular to line
        dark_count = 0
        search_range = 15
        
        for dist in range(-search_range, search_range + 1):
            sx = int(mid_x + dist * perp_dx)
            sy = int(mid_y + dist * perp_dy)
            
            if 0 <= sx < gray_roi.shape[1] and 0 <= sy < gray_roi.shape[0]:
                if gray_roi[sy, sx] < 100:
                    dark_count += 1
        
        return float(dark_count)
    
    def _select_2_dividers(self, candidates: List[Dict], 
                          orientation: str, w: int, h: int) -> List[Dict]:
        """
        Select the 2 internal dividing lines.
        
        Strategy:
        1. Cluster nearby lines
        2. Sort by thickness
        3. Find pair that divides space into thirds
        """
        if len(candidates) < 2:
            raise ValueError(f"Not enough {orientation} candidates: {len(candidates)}")
        
        # Cluster by position (perpendicular to line direction)
        clustered = self._cluster_by_position(candidates, orientation)
        
        if len(clustered) < 2:
            raise ValueError(f"Not enough distinct {orientation} lines after clustering")
        
        # Sort by thickness (descending)
        clustered.sort(key=lambda x: x['thickness'], reverse=True)
        
        # Find best pair that divides into thirds
        dimension = max(w, h)
        best_pair = self._find_dividing_pair(clustered, dimension, orientation)
        
        return best_pair
    
    def _cluster_by_position(self, candidates: List[Dict], 
                            orientation: str, threshold: float = 12) -> List[Dict]:
        """Cluster lines that are close together."""
        if not candidates:
            return []
        
        # Calculate position for each line (perpendicular distance)
        for cand in candidates:
            x1, y1, x2, y2 = cand['coords']
            mid_x = (x1 + x2) / 2
            mid_y = (y1 + y2) / 2
            
            # For horizontal lines, use y-position
            # For vertical lines, use x-position
            if orientation == 'horizontal':
                cand['position'] = mid_y
            else:
                cand['position'] = mid_x
        
        # Sort by position
        sorted_cands = sorted(candidates, key=lambda x: x['position'])
        
        # Cluster
        clusters = []
        current_cluster = [sorted_cands[0]]
        
        for cand in sorted_cands[1:]:
            if abs(cand['position'] - current_cluster[-1]['position']) <= threshold:
                current_cluster.append(cand)
            else:
                # Save cluster (pick thickest)
                best = max(current_cluster, key=lambda x: x['thickness'])
                clusters.append(best)
                current_cluster = [cand]
        
        # Don't forget last cluster
        if current_cluster:
            best = max(current_cluster, key=lambda x: x['thickness'])
            clusters.append(best)
        
        return clusters
    
    def _find_dividing_pair(self, clustered: List[Dict], 
                           dimension: int, orientation: str) -> List[Dict]:
        """Find pair that best divides space into thirds."""
        expected_pos1 = dimension / 3
        expected_pos2 = 2 * dimension / 3
        
        best_score = float('inf')
        best_pair = None
        
        for i in range(len(clustered)):
            for j in range(i + 1, len(clustered)):
                pos1 = min(clustered[i]['position'], clustered[j]['position'])
                pos2 = max(clustered[i]['position'], clustered[j]['position'])
                
                # Score based on how close to ideal thirds
                score = abs(pos1 - expected_pos1) + abs(pos2 - expected_pos2)
                
                # Bonus for thickness
                score -= (clustered[i]['thickness'] + clustered[j]['thickness']) * 0.3
                
                if score < best_score:
                    best_score = score
                    if clustered[i]['position'] < clustered[j]['position']:
                        best_pair = [clustered[i], clustered[j]]
                    else:
                        best_pair = [clustered[j], clustered[i]]
        
        if best_pair is None:
            # Fallback: just take 2 thickest
            sorted_thick = sorted(clustered, key=lambda x: x['thickness'], reverse=True)
            best_pair = sorted(sorted_thick[:2], key=lambda x: x['position'])
        
        return best_pair
    
    def _extrapolate_corners(self) -> np.ndarray:
        """
        Stage 4: Calculate grid corners from internal dividers.
        
        FIXED VERSION: Uses proper geometric calculation.
        """
        if len(self.internal_h_lines) < 2 or len(self.internal_v_lines) < 2:
            raise ValueError("Need 2 horizontal and 2 vertical internal lines")
        
        # Get the 4 internal divider lines
        h1_info = self.internal_h_lines[0]
        h2_info = self.internal_h_lines[1]
        v1_info = self.internal_v_lines[0]
        v2_info = self.internal_v_lines[1]
        
        # Extract coordinates
        h1_x1, h1_y1, h1_x2, h1_y2 = h1_info['coords']
        h2_x1, h2_y1, h2_x2, h2_y2 = h2_info['coords']
        v1_x1, v1_y1, v1_x2, v1_y2 = v1_info['coords']
        v2_x1, v2_y1, v2_x2, v2_y2 = v2_info['coords']
        
        # Calculate midpoints of the internal dividers
        h1_mid = ((h1_x1 + h1_x2) / 2, (h1_y1 + h1_y2) / 2)
        h2_mid = ((h2_x1 + h2_x2) / 2, (h2_y1 + h2_y2) / 2)
        v1_mid = ((v1_x1 + v1_x2) / 2, (v1_y1 + v1_y2) / 2)
        v2_mid = ((v2_x1 + v2_x2) / 2, (v2_y1 + v2_y2) / 2)
        
        # Calculate spacing between dividers
        # Distance between the 2 horizontal dividers
        h_distance = np.sqrt((h2_mid[0] - h1_mid[0])**2 + (h2_mid[1] - h1_mid[1])**2)
        # This represents 3 row-heights (since dividers are at 1/3 and 2/3)
        row_spacing = h_distance / 3
        
        # Distance between the 2 vertical dividers  
        v_distance = np.sqrt((v2_mid[0] - v1_mid[0])**2 + (v2_mid[1] - v1_mid[1])**2)
        # This represents 3 column-widths
        col_spacing = v_distance / 3
        
        print(f"  Grid spacing: row={row_spacing:.1f}px, col={col_spacing:.1f}px")
        
        # Get direction vectors for horizontal and vertical lines
        # Horizontal lines direction
        h_dx = h1_x2 - h1_x1
        h_dy = h1_y2 - h1_y1
        h_len = np.sqrt(h_dx**2 + h_dy**2)
        h_dx /= h_len
        h_dy /= h_len
        
        # Perpendicular to horizontal lines (points "up" in grid space)
        h_perp_x = -h_dy
        h_perp_y = h_dx
        
        # Vertical lines direction
        v_dx = v1_x2 - v1_x1
        v_dy = v1_y2 - v1_y1
        v_len = np.sqrt(v_dx**2 + v_dy**2)
        v_dx /= v_len
        v_dy /= v_len
        
        # Perpendicular to vertical lines (points "left" in grid space)
        v_perp_x = -v_dy
        v_perp_y = v_dx
        
        # Calculate the 4 outer boundary line positions
        # Top boundary: 3 row-spacings "above" h1 (in perpendicular direction)
        top_offset = 3 * row_spacing
        top_x = h1_mid[0] + h_perp_x * top_offset
        top_y = h1_mid[1] + h_perp_y * top_offset
        
        # Bottom boundary: 3 row-spacings "below" h2
        bottom_offset = 3 * row_spacing
        bottom_x = h2_mid[0] - h_perp_x * bottom_offset
        bottom_y = h2_mid[1] - h_perp_y * bottom_offset
        
        # Left boundary: 3 col-spacings "left" of v1
        left_offset = 3 * col_spacing
        left_x = v1_mid[0] + v_perp_x * left_offset
        left_y = v1_mid[1] + v_perp_y * left_offset
        
        # Right boundary: 3 col-spacings "right" of v2
        right_offset = 3 * col_spacing
        right_x = v2_mid[0] - v_perp_x * right_offset
        right_y = v2_mid[1] - v_perp_y * right_offset
        
        # Now find intersections of the boundary lines
        # Top line passes through (top_x, top_y) with direction (h_dx, h_dy)
        # Bottom line passes through (bottom_x, bottom_y) with direction (h_dx, h_dy)
        # Left line passes through (left_x, left_y) with direction (v_dx, v_dy)
        # Right line passes through (right_x, right_y) with direction (v_dx, v_dy)
        
        # Convert to line equations
        def point_dir_to_line(px, py, dx, dy):
            # Line through point (px, py) with direction (dx, dy)
            # Normal vector: (-dy, dx)
            a = -dy
            b = dx
            c = -(a * px + b * py)
            return (a, b, c)
        
        top_line = point_dir_to_line(top_x, top_y, h_dx, h_dy)
        bottom_line = point_dir_to_line(bottom_x, bottom_y, h_dx, h_dy)
        left_line = point_dir_to_line(left_x, left_y, v_dx, v_dy)
        right_line = point_dir_to_line(right_x, right_y, v_dx, v_dy)
        
        # Calculate 4 corner intersections
        top_left = self._line_intersection(left_line, top_line)
        top_right = self._line_intersection(right_line, top_line)
        bottom_right = self._line_intersection(right_line, bottom_line)
        bottom_left = self._line_intersection(left_line, bottom_line)
        
        corners = np.array([
            top_left,
            top_right,
            bottom_right,
            bottom_left
        ], dtype=np.float32)
        
        # Add ROI offset
        offset_x = self.coarse_region['x']
        offset_y = self.coarse_region['y']
        corners[:, 0] += offset_x
        corners[:, 1] += offset_y
        
        # Constrain to image bounds
        h_img, w_img = self.image.shape[:2]
        corners[:, 0] = np.clip(corners[:, 0], 0, w_img - 1)
        corners[:, 1] = np.clip(corners[:, 1], 0, h_img - 1)
        
        return corners
    
    def _get_line_equation(self, line_dict: Dict) -> Tuple[float, float, float, float, float]:
        """
        Get line equation and direction.
        Returns: (a, b, c, dx, dy) where:
        - ax + by + c = 0 (normalized)
        - (dx, dy) is the unit direction vector
        """
        x1, y1, x2, y2 = line_dict['coords']
        
        # Direction vector
        dx = x2 - x1
        dy = y2 - y1
        length = np.sqrt(dx**2 + dy**2)
        
        if length > 0:
            dx /= length
            dy /= length
        
        # Normal vector (perpendicular to direction)
        a = -dy
        b = dx
        c = -(a * x1 + b * y1)
        
        return (a, b, c, dx, dy)
    
    def _line_intersection(self, line1: Tuple[float, float, float],
                          line2: Tuple[float, float, float]) -> Tuple[float, float]:
        """Find intersection point of two lines: a1*x + b1*y + c1 = 0."""
        a1, b1, c1 = line1
        a2, b2, c2 = line2
        
        det = a1 * b2 - a2 * b1
        
        if abs(det) < 1e-10:
            # Lines are parallel
            return (0, 0)
        
        x = (b1 * c2 - b2 * c1) / det
        y = (a2 * c1 - a1 * c2) / det
        
        return (x, y)
    
    def visualize_detection(self) -> np.ndarray:
        """Visualize with correctly slanted lines."""
        vis = self.image.copy()
        h_img, w_img = vis.shape[:2]
        
        offset_x = self.coarse_region['x']
        offset_y = self.coarse_region['y']
        
        # Draw internal horizontal dividers (RED)
        for line_dict in self.internal_h_lines:
            x1, y1, x2, y2 = line_dict['coords']
            x1 += offset_x
            y1 += offset_y
            x2 += offset_x
            y2 += offset_y
            
            # Extend line across image
            if x2 != x1:
                m = (y2 - y1) / (x2 - x1)
                b = y1 - m * x1
                y_start = int(b)
                y_end = int(m * w_img + b)
                cv2.line(vis, (0, y_start), (w_img, y_end), (0, 0, 255), 3)
            else:
                cv2.line(vis, (x1, 0), (x1, h_img), (0, 0, 255), 3)
        
        # Draw internal vertical dividers (BLUE)
        for line_dict in self.internal_v_lines:
            x1, y1, x2, y2 = line_dict['coords']
            x1 += offset_x
            y1 += offset_y
            x2 += offset_x
            y2 += offset_y
            
            if y2 != y1:
                m = (y2 - y1) / (x2 - x1) if x2 != x1 else float('inf')
                if abs(m) < 100:  # Not too vertical
                    b = y1 - m * x1
                    x_top = int(-b / m) if m != 0 else x1
                    x_bottom = int((h_img - b) / m) if m != 0 else x1
                    cv2.line(vis, (x_top, 0), (x_bottom, h_img), (255, 0, 0), 3)
                else:
                    cv2.line(vis, (x1, 0), (x1, h_img), (255, 0, 0), 3)
        
        # Draw final grid corners and boundary (GREEN)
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
        
        # Add rotation info
        cv2.putText(vis, f"Rotation: {self.grid_rotation:.1f}deg", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
        return vis
    
    def extract_and_warp_grid(self, output_size: int = 450) -> np.ndarray:
        """Extract and warp to perfect square."""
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


def test_refined_detector(image_path: str):
    """Test the refined detector."""
    print("\n" + "=" * 70)
    print(" REFINED ROTATION-ALIGNED SUDOKU DETECTOR")
    print("=" * 70 + "\n")
    
    try:
        detector = RefinedRotationDetector(image_path)
        corners = detector.find_sudoku_grid()
        
        print("\n" + "=" * 70)
        print("RESULTS")
        print("=" * 70)
        print(f"\nRotation: {detector.grid_rotation:.2f}°")
        print(f"\nCorners:")
        for i, corner in enumerate(corners):
            print(f"  {i}: ({corner[0]:.1f}, {corner[1]:.1f})")
        
        vis = detector.visualize_detection()
        cv2.imwrite("ocr-debug-cells/detection_result.jpg", vis)
        print(f"\n✓ Saved 'detection_result.jpg'")
        print("  RED lines = internal horizontal dividers")
        print("  BLUE lines = internal vertical dividers")
        print("  GREEN box = extrapolated grid boundary")
        
        warped = detector.extract_and_warp_grid(450)
        cv2.imwrite("ocr-debug-cells/warped_grid.jpg", warped)
        
        cells = detector.extract_cells()
        os.makedirs("cells", exist_ok=True)
        
        for r in range(9):
            for c in range(9):
                processed = detector.preprocess_for_ocr(cells[r][c])
                cv2.imwrite(f"cells/r{r}_c{c}.jpg", processed)
        
        print(f"✓ Saved warped grid and 81 cells")
        
        print("\n" + "=" * 70)
        print("✅ SUCCESS!")
        print("=" * 70 + "\n")
        
    except Exception as e:
        print(f"\n❌ FAILED: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    test_refined_detector("/Users/harikorivi/Documents/GitHub/Suduko/src/resources/test_image.png")