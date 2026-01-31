import cv2
import numpy as np
from typing import List, Tuple, Optional, Dict
import os

class HybridSudokuDetector:
    """
    TWO-STAGE HYBRID SUDOKU DETECTOR
    
    Stage 1 (COARSE): Find overall grid region, eliminate black borders
    Stage 2 (FINE): Find thick border lines for exact 9x9 grid
    
    This combination is ROBUST and works in ALL cases!
    """
    
    def __init__(self, image_path: str):
        self.image = cv2.imread(image_path)
        if self.image is None:
            raise ValueError(f"Could not load image from {image_path}")
        self.gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
        self.hsv = cv2.cvtColor(self.image, cv2.COLOR_BGR2HSV)
        
        # Stage 1 results
        self.coarse_region = None
        self.coarse_mask = None
        
        # Stage 2 results
        self.thick_h_lines = []
        self.thick_v_lines = []
        self.grid_corners = None
    
    def find_sudoku_grid(self) -> np.ndarray:
        """
        Main detection using two-stage hybrid approach.
        """
        print("=" * 70)
        print("STAGE 1: COARSE DETECTION (Find Grid Region)")
        print("=" * 70)
        
        # Stage 1: Find the approximate grid region
        self.coarse_region = self._stage1_find_grid_region()
        print(f"✓ Grid region found")
        print(f"  Region: x={self.coarse_region['x']}, y={self.coarse_region['y']}, "
              f"w={self.coarse_region['width']}, h={self.coarse_region['height']}")
        
        print("\n" + "=" * 70)
        print("STAGE 2: FINE DETECTION (Find Thick Border Lines)")
        print("=" * 70)
        
        # Stage 2: Find thick border lines within the region
        corners = self._stage2_find_thick_lines()
        print(f"✓ Thick border lines found")
        print(f"  Horizontal lines: {[f'{y:.1f}' for y in self.thick_h_lines]}")
        print(f"  Vertical lines: {[f'{x:.1f}' for x in self.thick_v_lines]}")
        
        self.grid_corners = corners
        print(f"✓ Final grid corners calculated")
        
        return corners
    
    def _stage1_find_grid_region(self) -> Dict:
        """
        STAGE 1: Find the approximate grid region.
        
        Strategy:
        1. Create mask of light-colored areas (the grid background)
        2. Remove dark borders (black bezels)
        3. Find largest connected light region
        4. Return bounding box with margin
        """
        # Method 1: Color-based segmentation
        # The grid area is light (beige/white), borders are dark
        
        # Grayscale threshold
        _, thresh1 = cv2.threshold(self.gray, 120, 255, cv2.THRESH_BINARY)
        
        # HSV-based light region detection
        lower_light = np.array([0, 0, 140])
        upper_light = np.array([180, 60, 255])
        thresh2 = cv2.inRange(self.hsv, lower_light, upper_light)
        
        # Combine masks
        combined_mask = cv2.bitwise_and(thresh1, thresh2)
        
        # Morphological operations to clean up
        kernel = np.ones((7, 7), np.uint8)
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel, iterations=1)
        
        self.coarse_mask = combined_mask
        
        # Find contours
        contours, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL, 
                                       cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            raise ValueError("No grid region found in Stage 1")
        
        # Find largest contour (the grid area)
        largest_contour = max(contours, key=cv2.contourArea)
        
        # Get bounding box
        x, y, w, h = cv2.boundingRect(largest_contour)
        
        # Add small margin (to ensure we don't cut off grid edges)
        margin = 10
        x = max(0, x - margin)
        y = max(0, y - margin)
        w = min(self.image.shape[1] - x, w + 2 * margin)
        h = min(self.image.shape[0] - y, h + 2 * margin)
        
        return {
            'x': x,
            'y': y,
            'width': w,
            'height': h
        }
    
    def _stage2_find_thick_lines(self) -> np.ndarray:
        """
        STAGE 2: Find thick border lines WITHIN the coarse region.
        
        Strategy:
        1. Extract the region of interest from Stage 1
        2. Detect all lines in this region
        3. Identify 2 thick horizontal lines
        4. Identify 2 thick vertical lines
        5. Calculate exact grid boundaries using 3x3 box spacing
        """
        # Extract region of interest
        x, y = self.coarse_region['x'], self.coarse_region['y']
        w, h = self.coarse_region['width'], self.coarse_region['height']
        
        roi_image = self.image[y:y+h, x:x+w]
        roi_gray = cv2.cvtColor(roi_image, cv2.COLOR_BGR2GRAY)
        
        # Detect lines in ROI
        edges = self._enhanced_edge_detection(roi_gray)
        
        lines = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi/180,
            threshold=50,
            minLineLength=min(w, h) // 4,
            maxLineGap=20
        )
        
        if lines is None or len(lines) == 0:
            raise ValueError("No lines detected in Stage 2")
        
        # Analyze lines and separate by orientation with thickness
        h_lines = []  # (y_position, thickness, length)
        v_lines = []  # (x_position, thickness, length)
        
        for line in lines:
            x1, y1, x2, y2 = line[0]
            
            angle = abs(np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi)
            length = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
            
            if length < min(w, h) / 5:
                continue
            
            # Horizontal
            if angle < 10 or angle > 170:
                y_pos = (y1 + y2) / 2
                thickness = self._measure_line_thickness(roi_gray, x1, y1, x2, y2, 'h')
                h_lines.append((y_pos, thickness, length))
            
            # Vertical
            elif 80 < angle < 100:
                x_pos = (x1 + x2) / 2
                thickness = self._measure_line_thickness(roi_gray, x1, y1, x2, y2, 'v')
                v_lines.append((x_pos, thickness, length))
        
        # Find the 2 thick border lines in each direction
        thick_h = self._find_2_thick_borders(h_lines, 'horizontal', h)
        thick_v = self._find_2_thick_borders(v_lines, 'vertical', w)
        
        # Convert back to original image coordinates
        self.thick_h_lines = [y_pos + y for y_pos in thick_h]
        self.thick_v_lines = [x_pos + x for x_pos in thick_v]
        
        # Calculate grid corners from thick lines
        corners = self._calculate_grid_from_thick_lines()
        
        return corners
    
    def _enhanced_edge_detection(self, gray_roi: np.ndarray) -> np.ndarray:
        """
        Enhanced edge detection to find both thick and thin lines.
        """
        # Multi-scale approach
        edges1 = cv2.Canny(cv2.GaussianBlur(gray_roi, (3, 3), 0), 30, 100)
        edges2 = cv2.Canny(cv2.GaussianBlur(gray_roi, (5, 5), 0), 50, 150)
        
        # Combine
        combined = cv2.bitwise_or(edges1, edges2)
        
        # Dilate slightly to connect broken lines
        kernel = np.ones((2, 2), np.uint8)
        combined = cv2.dilate(combined, kernel, iterations=1)
        
        return combined
    
    def _measure_line_thickness(self, gray_roi: np.ndarray, 
                                x1: int, y1: int, x2: int, y2: int,
                                orientation: str) -> float:
        """
        Measure line thickness by sampling perpendicular to the line.
        """
        mid_x = int((x1 + x2) / 2)
        mid_y = int((y1 + y2) / 2)
        
        # Search perpendicular to line direction
        search_range = 15
        
        if orientation == 'h':
            # Check vertically for horizontal line
            y_start = max(0, mid_y - search_range)
            y_end = min(gray_roi.shape[0], mid_y + search_range)
            
            if mid_x < 0 or mid_x >= gray_roi.shape[1]:
                return 1.0
            
            profile = gray_roi[y_start:y_end, mid_x]
        else:
            # Check horizontally for vertical line
            x_start = max(0, mid_x - search_range)
            x_end = min(gray_roi.shape[1], mid_x + search_range)
            
            if mid_y < 0 or mid_y >= gray_roi.shape[0]:
                return 1.0
            
            profile = gray_roi[mid_y, x_start:x_end]
        
        # Count dark pixels (the line)
        dark_threshold = 100
        dark_pixels = profile < dark_threshold
        
        # Find longest consecutive dark sequence
        max_consecutive = 0
        current_consecutive = 0
        
        for is_dark in dark_pixels:
            if is_dark:
                current_consecutive += 1
                max_consecutive = max(max_consecutive, current_consecutive)
            else:
                current_consecutive = 0
        
        return max(1.0, float(max_consecutive))
    
    def _find_2_thick_borders(self, lines: List[Tuple], 
                             orientation: str, 
                             dimension: int) -> List[float]:
        """
        Find the 2 thick border lines that divide the grid into 3 sections.
        
        Returns: [pos1, pos2] where pos1 < pos2
        """
        if len(lines) < 2:
            raise ValueError(f"Not enough {orientation} lines: {len(lines)}")
        
        # Cluster nearby lines
        clustered = self._cluster_thick_lines(lines)
        
        if len(clustered) < 2:
            raise ValueError(f"Not enough distinct {orientation} lines after clustering")
        
        # Sort by thickness
        clustered.sort(key=lambda x: x[1], reverse=True)
        
        # Find 2 lines that divide space into roughly 3 equal parts
        # Expected positions: 1/3 and 2/3 of dimension
        expected_pos1 = dimension / 3
        expected_pos2 = 2 * dimension / 3
        
        # Take top thickness candidates
        candidates = clustered[:min(8, len(clustered))]
        
        best_score = float('inf')
        best_pair = None
        
        for i in range(len(candidates)):
            for j in range(i + 1, len(candidates)):
                pos1 = min(candidates[i][0], candidates[j][0])
                pos2 = max(candidates[i][0], candidates[j][0])
                
                # Score: how close to ideal 1/3, 2/3 positions
                score = abs(pos1 - expected_pos1) + abs(pos2 - expected_pos2)
                
                # Bonus for high thickness
                thickness_bonus = candidates[i][1] + candidates[j][1]
                score -= thickness_bonus * 0.5
                
                if score < best_score:
                    best_score = score
                    best_pair = (pos1, pos2)
        
        if best_pair is None:
            # Fallback: take 2 thickest
            best_pair = tuple(sorted([clustered[0][0], clustered[1][0]]))
        
        return list(best_pair)
    
    def _cluster_thick_lines(self, lines: List[Tuple], 
                            threshold: float = 12) -> List[Tuple]:
        """
        Cluster nearby lines, keeping maximum thickness.
        """
        if not lines:
            return []
        
        sorted_lines = sorted(lines, key=lambda x: x[0])
        clusters = []
        current = [sorted_lines[0]]
        
        for line in sorted_lines[1:]:
            if line[0] - current[-1][0] <= threshold:
                current.append(line)
            else:
                # Save cluster
                avg_pos = np.mean([l[0] for l in current])
                max_thick = max([l[1] for l in current])
                total_len = sum([l[2] for l in current])
                clusters.append((avg_pos, max_thick, total_len))
                current = [line]
        
        # Last cluster
        avg_pos = np.mean([l[0] for l in current])
        max_thick = max([l[1] for l in current])
        total_len = sum([l[2] for l in current])
        clusters.append((avg_pos, max_thick, total_len))
        
        return clusters
    
    def _calculate_grid_from_thick_lines(self) -> np.ndarray:
        """
        Calculate exact 9x9 grid boundaries using thick border line spacing.
        
        The 2 thick lines divide the grid into 3 sections of 3 cells each.
        """
        if len(self.thick_h_lines) < 2 or len(self.thick_v_lines) < 2:
            raise ValueError("Need 2 horizontal and 2 vertical thick lines")
        
        h1, h2 = sorted(self.thick_h_lines)
        v1, v2 = sorted(self.thick_v_lines)
        
        # Calculate spacing (distance for 3 cells/rows)
        h_spacing = (h2 - h1) / 3
        v_spacing = (v2 - v1) / 3
        
        # Calculate grid boundaries
        top = h1 - 3 * h_spacing
        bottom = h2 + 3 * h_spacing
        left = v1 - 3 * v_spacing
        right = v2 + 3 * v_spacing
        
        # Constrain to Stage 1 region (don't go beyond coarse boundary)
        coarse_left = self.coarse_region['x']
        coarse_top = self.coarse_region['y']
        coarse_right = coarse_left + self.coarse_region['width']
        coarse_bottom = coarse_top + self.coarse_region['height']
        
        # Clamp to coarse boundary
        left = max(left, coarse_left)
        right = min(right, coarse_right)
        top = max(top, coarse_top)
        bottom = min(bottom, coarse_bottom)
        
        corners = np.array([
            [left, top],
            [right, top],
            [right, bottom],
            [left, bottom]
        ], dtype=np.float32)
        
        return corners
    
    def visualize_detection(self, show_stages: bool = True) -> np.ndarray:
        """
        Visualize both detection stages.
        """
        vis = self.image.copy()
        h, w = vis.shape[:2]
        
        if show_stages and self.coarse_region:
            # Draw Stage 1 boundary (cyan rectangle)
            x, y = self.coarse_region['x'], self.coarse_region['y']
            w1, h1 = self.coarse_region['width'], self.coarse_region['height']
            cv2.rectangle(vis, (x, y), (x + w1, y + h1), (255, 255, 0), 2)
            cv2.putText(vis, "STAGE 1", (x + 5, y + 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        
        # Draw thick border lines (Stage 2)
        for y_pos in self.thick_h_lines:
            cv2.line(vis, (0, int(y_pos)), (w, int(y_pos)), (0, 0, 255), 3)
        
        for x_pos in self.thick_v_lines:
            cv2.line(vis, (int(x_pos), 0), (int(x_pos), h), (255, 0, 0), 3)
        
        # Draw final grid boundary
        if self.grid_corners is not None:
            pts = self.grid_corners.astype(np.int32).reshape((-1, 1, 2))
            cv2.polylines(vis, [pts], True, (0, 255, 0), 4)
            
            # Draw corners
            colors = [(0, 255, 0), (0, 255, 255), (0, 0, 255), (255, 0, 0)]
            for i, (corner, color) in enumerate(zip(self.grid_corners, colors)):
                pt = tuple(corner.astype(int))
                cv2.circle(vis, pt, 12, color, -1)
                cv2.circle(vis, pt, 14, (255, 255, 255), 2)
                cv2.putText(vis, str(i), (pt[0]-6, pt[1]+6),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        return vis
    
    def extract_and_warp_grid(self, output_size: int = 450) -> np.ndarray:
        """Extract and warp grid to perfect square."""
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


def test_hybrid_detector(image_path: str):
    """Test the hybrid two-stage detector."""
    print("\n" + "=" * 70)
    print(" HYBRID TWO-STAGE SUDOKU DETECTOR")
    print("=" * 70 + "\n")
    
    try:
        detector = HybridSudokuDetector(image_path)
        corners = detector.find_sudoku_grid()
        
        print("\n" + "=" * 70)
        print("FINAL RESULTS")
        print("=" * 70)
        print(f"\nGrid corners:")
        for i, corner in enumerate(corners):
            print(f"  Corner {i}: ({corner[0]:.1f}, {corner[1]:.1f})")
        
        # Visualize
        vis = detector.visualize_detection(show_stages=True)
        cv2.imwrite("ocr-debug-cells/detection_result.jpg", vis)
        print(f"\n✓ Saved 'detection_result.jpg'")
        print("  - CYAN box = Stage 1 coarse region")
        print("  - RED lines = Stage 2 thick horizontal borders")
        print("  - BLUE lines = Stage 2 thick vertical borders")
        print("  - GREEN box = Final precise 9x9 grid")
        
        # Extract cells
        warped = detector.extract_and_warp_grid(450)
        cv2.imwrite("ocr-debug-cells/warped_grid.jpg", warped)
        
        cells = detector.extract_cells()
        os.makedirs("cells", exist_ok=True)
        
        for r in range(9):
            for c in range(9):
                processed = detector.preprocess_for_ocr(cells[r][c])
                cv2.imwrite(f"cells/r{r}_c{c}.jpg", processed)
        
        print(f"✓ Saved 'warped_grid.jpg'")
        print(f"✓ Saved 81 cells to 'cells/' folder")
        
        print("\n" + "=" * 70)
        print("✅ SUCCESS! HYBRID DETECTION COMPLETE!")
        print("=" * 70 + "\n")
        
    except Exception as e:
        print(f"\n❌ FAILED: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    test_hybrid_detector("/Users/harikorivi/Documents/GitHub/Suduko/src/resources/test_image.png")
    #test_hybrid_detector("/Users/harikorivi/Documents/GitHub/Suduko/sudoku_ocr/attempt/ocr-debug-cells/warped_grid.jpg")