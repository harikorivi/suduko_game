package com.example.sudoku.solver;

/**
 * Provides a backtracking-based solution for standard 9x9 Sudoku.
 */
import java.util.List;

public class SudokuSolver {

    public static class SolutionResult {
        private final boolean solvable;
        private final boolean unique;
        private final int[][] solution;

        public SolutionResult(boolean solvable, boolean unique, int[][] solution) {
            this.solvable = solvable;
            this.unique = unique;
            this.solution = solution;
        }

        public boolean isSolvable() { return solvable; }
        public boolean isUnique() { return unique; }
        public int[][] getSolution() { return solution; }
    }

    /**
     * Tries to solve the given Sudoku puzzle.
     * Returns SolutionResult (solvable, unique, solution matrix).
     * Unique is true if exactly one solution found, false if >1.
     */
    public static List<int[][]> solveAll(int[][] inputGrid, int maxSolutions) {
        int[][] grid = new int[9][9];
        for (int i = 0; i < 9; i++)
            System.arraycopy(inputGrid[i], 0, grid[i], 0, 9);

        List<int[][]> solutions = new java.util.ArrayList<>();
        solveAllBacktrack(grid, 0, 0, solutions, maxSolutions <= 0 ? Integer.MAX_VALUE : maxSolutions);
        return solutions;
    }

    // Finds up to maxSolutions using backtracking; for each solution, saves a new grid to results.
    private static boolean solveAllBacktrack(int[][] grid, int row, int col, java.util.List<int[][]> results, int maxSols) {
        if (row == 9) {
            int[][] sol = new int[9][9];
            for (int i = 0; i < 9; i++) System.arraycopy(grid[i], 0, sol[i], 0, 9);
            results.add(sol);
            return results.size() >= maxSols;
        }
        if (grid[row][col] != 0) {
            int nextCol = (col + 1) % 9;
            int nextRow = row + (nextCol == 0 ? 1 : 0);
            return solveAllBacktrack(grid, nextRow, nextCol, results, maxSols);
        }
        for (int n = 1; n <= 9; n++) {
            if (isValid(grid, row, col, n)) {
                grid[row][col] = n;
                int nextCol = (col + 1) % 9;
                int nextRow = row + (nextCol == 0 ? 1 : 0);
                boolean enough = solveAllBacktrack(grid, nextRow, nextCol, results, maxSols);
                grid[row][col] = 0;
                if (enough) return true;
            }
        }
        return false;
    }

    private static boolean isValid(int[][] grid, int row, int col, int val) {
        for (int i = 0; i < 9; i++)
            if (grid[row][i] == val || grid[i][col] == val)
                return false;
        int bRow = (row / 3) * 3, bCol = (col / 3) * 3;
        for (int i = bRow; i < bRow + 3; i++)
            for (int j = bCol; j < bCol + 3; j++)
                if (grid[i][j] == val)
                    return false;
        return true;
    }
}
