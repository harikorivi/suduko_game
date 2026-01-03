package com.example.sudoku.dto;

/**
 * Response payload containing the solved Sudoku grid and metadata.
 */
public class SudokuResponse {

    private int[][] solution;
    private long timeMs;
    private boolean unique;

    public SudokuResponse() {
    }

    public SudokuResponse(int[][] solution, long timeMs, boolean unique) {
        this.solution = solution;
        this.timeMs = timeMs;
        this.unique = unique;
    }

    public int[][] getSolution() {
        return solution;
    }

    public void setSolution(int[][] solution) {
        this.solution = solution;
    }

    public long getTimeMs() {
        return timeMs;
    }

    public void setTimeMs(long timeMs) {
        this.timeMs = timeMs;
    }

    public boolean isUnique() {
        return unique;
    }

    public void setUnique(boolean unique) {
        this.unique = unique;
    }
}
