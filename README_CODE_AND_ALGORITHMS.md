# Sudoku Solver REST API — Code and Algorithm Walkthrough

## Overview

This project provides:
- A robust Java/Spring Boot REST API that solves standard 9x9 Sudoku puzzles.
- A frontend UI for fast entry/testing and navigation of **all possible solutions** (not just unique solutions, but also puzzles with multiple possible completions).

This document explains, **pin-to-pin**, the structure, behavior, and especially the algorithms behind finding all solutions.

---

## Core Backend Structure

- **/src/main/java/com/example/sudoku/SudokuApplication.java:** Spring Boot entrypoint.
- **/src/main/java/com/example/sudoku/controller/SudokuController.java:** REST API controller. Handles POST `/api/v1/sudoku/solve`.
- **/src/main/java/com/example/sudoku/service/SudokuService.java:** Calls the solver and assembles result(s).
- **/src/main/java/com/example/sudoku/solver/SudokuSolver.java:** Core Sudoku backtracking solver.
- **/src/main/java/com/example/sudoku/validation/SudokuValidator.java:** Validates inputs for 9x9 structure, cell value range, and initial constraint compliance.
- **/src/main/resources/static/index.html:** Interactive UI, handles multi-solution display, grid entry, and debug tools.

---

## Algorithm Details

### 1. Validation

- **Structural validation:** Ensures incoming grid is a 9×9 integer matrix, all values in [0,9].
- **Constraint validation:** Checks initial clue values do not violate Sudoku row, column, or subgrid rules.

### 2. Backtracking Solver (All Possibilities)

Found in **SudokuSolver.java**, the pin-to-pin process for finding **ALL** solutions works as:

```java
public static List<int[][]> solveAll(int[][] inputGrid, int maxSolutions)
```

#### Steps:

1. **Input preparation:** Copies user-provided grid into a private board.
2. **List<int[][]> solutions:** Stores each unique found solution (9x9 matrices).
3. **Backtracking recursion** (`solveAllBacktrack`):
   - If row == 9, solution found:
     - Copies the board into a new int[9][9], adds to solutions.
   - If current cell is preset (nonzero), move to next cell.
   - Else, try all possible values (1–9):
     - If placing value does not violate Sudoku constraint:
       - Place value, go deeper (recurse) for next cell.
       - After recursion, reset cell to blank (0) (backtrack).
   - Returns early if the solution count has reached maxSolutions, for efficiency.
4. **Returns all valid final states** found: unique, multiple, or zero.

#### Key algorithmic points:
- **No uniqueness constraint:** All possible solutions are collected. If maxSolutions == 1, this is equivalent to "give me one solution."
- **DFS search:** Standard depth-first backtracking, classic for constraint satisfaction/search like Sudoku.

---

### 3. REST Controller API

- Accepts JSON `{ "grid": [ ... ] }`, POST to `/api/v1/sudoku/solve`.
- Optional `maxSolutions` GET param (defaults to 3 or 10).
- Returns JSON `{ "solutions": [ [ grid1 ], [ grid2 ], ... ] }`.

### 4. UI

- Allows grid entry cell-by-cell, or by pasting full arrays as text/JS/JSON/CSV.
- Submits the grid as JSON; receives all solutions and displays in a human-friendly panel per solution.
- Pagination lets users step through each possible solution matrix.

---

## Pseudocode for All Solutions

The Java code is textbook DFS/backtracking. For clarity, here's the logic in language-agnostic pseudocode:

```
function solveAllBoards(board, maxSolutions):
    if board is completely filled:
        save board as solution
        if numSolutions >= maxSolutions: return true  // stop
        return false
    (row, col) = next empty cell
    for value in 1..9:
        if placing value is allowed:
            board[row][col] = value
            if solveAllBoards(board, maxSolutions): return true
            board[row][col] = 0   // backtrack
    return false
```

- All found solutions are stored for final return.

## Algorithm Complexity

- **Time:** Exponential in the number of empty cells; practical 9x9 Sudoku with reasonable number of clues is fast.
- **Space:** Proportional to number of solutions found × 9x9, negligible for small maxSolutions.

---

## Main Algorithms Used

- **Backtracking + Early Constraint Pruning:** Standard DFS/backtrack, with row/col/box lookahead for legal moves.
- **Solution Accumulation:** Collects all possible boards satisfying final constraints.
- **Input Validation and Row/Col/Subgrid Checking:** Prevents wasting time on illegal initial states.

## Typical Scenarios Supported

- **Unique solution:** Returns only one solution.
- **Multiple solutions:** Flexible upper bound (default 10, override via API). Each solution returns as a matrix.
- **Unsolvable:** Returns empty array/422 error.
- **Debug and UI:** All solutions can be checked visually, and debug tools make analysis rapid for any puzzle.

---

## Further Improvements

- **Heuristic improvements:** Upgrade backtracking to use constraint propagation (e.g., most-constrained cell first).
- **DLX/Knuth's Algorithm X:** For highly optimal all-solutions enumeration in harder/larger puzzles.
- **Asynchronous UI rendering or export:** For rapid solution preview on mobile/desktop.

---

## Summary

- **All code is modular, clear, and standard for Sudoku solution and debugging.**
- **Algorithms used:** Constraint-checked DFS backtracking, no uniqueness/pruning, stops at maxSolutions for efficiency.

*Fast, robust, and extensible for both unique and all-solutions Sudoku research.*
