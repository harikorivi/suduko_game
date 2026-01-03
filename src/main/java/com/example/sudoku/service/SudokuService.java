package com.example.sudoku.service;

import com.example.sudoku.dto.SudokuRequest;
import com.example.sudoku.dto.SudokuResponse;
import com.example.sudoku.validation.SudokuValidator;
import com.example.sudoku.solver.SudokuSolver;
import org.springframework.stereotype.Service;
import java.util.List;

@Service
public class SudokuService {

    public static class NoSolutionException extends RuntimeException {
        public NoSolutionException(String message) {
            super(message);
        }
    }

    /**
     * Validates the request and returns a solved puzzle.
     *
     * @param request incoming request containing the grid
     * @return response with solution, elapsed time and uniqueness flag
     */
    /**
     * Returns all solutions for a given Sudoku; up to maxSolutions or 10 by default.
     * Returns a list of 0 or more solutions (empty if unsolvable).
     */
    public List<int[][]> solveAll(SudokuRequest request, int maxSolutions) {
        SudokuValidator.validate(request);
        long start = System.currentTimeMillis();
        List<int[][]> sols = SudokuSolver.solveAll(request.getGrid(), maxSolutions <= 0 ? 10 : maxSolutions);
        long elapsed = System.currentTimeMillis() - start;
        // Optionally: log or handle elapsed
        return sols;
    }
}
