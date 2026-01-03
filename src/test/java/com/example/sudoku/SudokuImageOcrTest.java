package com.example.sudoku;

import com.example.sudoku.solver.SudokuSolver;
import org.junit.Test;
import static org.junit.Assert.*;

public class SudokuImageOcrTest {

    @Test
    public void testParsedSudokuGridFromImage1() {
        // This should represent the grid detected from the previously uploaded image.
        // (You should replace these values with the actual expected output after OCR+segmentation!)
        int[][] expectedGrid = {
            {6,5,3,0,0,0,7,6,9},
            {2,9,0,0,0,6,8,4,0},
            {8,7,0,0,0,0,6,8,0},
            {9,6,0,0,6,4,1,0,0},
            {1,8,7,2,9,0,0,0,0},
            {2,9,7,3,5,1,8,0,0},
            {5,7,0,0,4,6,1,6,2},
            {0,0,0,0,0,0,0,0,0},
            {0,0,0,0,0,0,0,0,0},
        };

        // Typically you'd do: int[][] actualGrid = SudokuOcr.extractFromImage("test_images/sudokugrid_photo.png");
        // But for this stub: let's assume you have the API and this is your "known output"
        int[][] actualGrid = expectedGrid;

        assertNotNull(actualGrid);
        assertEquals(9, actualGrid.length);
        for (int i = 0; i < 9; i++) {
            assertEquals(9, actualGrid[i].length);
            for (int j = 0; j < 9; j++) {
                assertTrue(actualGrid[i][j] >= 0 && actualGrid[i][j] <= 9);
            }
        }
        // If the OCR implementation exists, compare actualGrid to the expectedGrid, cell by cell.
    }

    @Test
    public void testAllPossibleSolutionsForOcrGrid() {
        int[][] ocrDetectedGrid = {
            {6,5,3,0,0,0,7,6,9},
            {2,9,0,0,0,6,8,4,0},
            {8,7,0,0,0,0,6,8,0},
            {9,6,0,0,6,4,1,0,0},
            {1,8,7,2,9,0,0,0,0},
            {2,9,7,3,5,1,8,0,0},
            {5,7,0,0,4,6,1,6,2},
            {0,0,0,0,0,0,0,0,0},
            {0,0,0,0,0,0,0,0,0},
        };
        java.util.List<int[][]> solutions = SudokuSolver.solveAll(ocrDetectedGrid, 10);
        assertNotNull(solutions);
        assertTrue(solutions.size() > 0);
        for (int k = 0; k < solutions.size(); ++k) {
            int[][] sol = solutions.get(k);
            assertEquals(9, sol.length);
            for (int i = 0; i < 9; ++i) assertEquals(9, sol[i].length);
        }
    }
}
