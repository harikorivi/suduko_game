package com.example.sudoku.dto;

import javax.validation.constraints.NotNull;
import javax.validation.constraints.Size;

/**
 * Request payload containing a 9x9 Sudoku grid.
 * Empty cells are represented by 0.
 */
public class SudokuRequest {

    @NotNull(message = "grid must not be null")
    @Size(min = 9, max = 9, message = "grid must have exactly 9 rows")
    private int[][] grid;

    public int[][] getGrid() {
        return grid;
    }

    public void setGrid(int[][] grid) {
        this.grid = grid;
    }
}
