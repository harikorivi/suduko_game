package com.example.sudoku.validation;

import com.example.sudoku.dto.SudokuRequest;

public class SudokuValidator {

    /**
     * Validates the input for grid structure, allowed values, and sudoku constraints.
     * Throws IllegalArgumentException if validation fails.
     *
     * @param request The SudokuRequest object containing the grid.
     */
    public static void validate(SudokuRequest request) {
        int[][] grid = request.getGrid();

        if (grid == null || grid.length != 9) {
            throw new IllegalArgumentException("Grid must have exactly 9 rows.");
        }
        for (int i = 0; i < 9; i++) {
            if (grid[i] == null || grid[i].length != 9) {
                throw new IllegalArgumentException("Each row must have exactly 9 columns.");
            }
        }

        // Value range check
        for (int i = 0; i < 9; i++) {
            for (int j = 0; j < 9; j++) {
                int val = grid[i][j];
                if (val < 0 || val > 9) {
                    throw new IllegalArgumentException("Cell values must be between 0 and 9.");
                }
                // Sudoku rule: duplicate in row/col/box is not checked yet
            }
        }

        // Row, column, subgrid uniqueness validation
        boolean[][] row = new boolean[9][10];
        boolean[][] col = new boolean[9][10];
        boolean[][] box = new boolean[9][10];

        for (int i = 0; i < 9; i++) {
            for (int j = 0; j < 9; j++) {
                int val = grid[i][j];
                if (val != 0) {
                    if (row[i][val]) {
                        throw new IllegalArgumentException("Duplicate value in row " + i);
                    }
                    if (col[j][val]) {
                        throw new IllegalArgumentException("Duplicate value in column " + j);
                    }
                    int b = (i/3)*3 + (j/3);
                    if (box[b][val]) {
                        throw new IllegalArgumentException("Duplicate value in 3x3 box " + b);
                    }
                    row[i][val] = true;
                    col[j][val] = true;
                    box[b][val] = true;
                }
            }
        }
    }
}
