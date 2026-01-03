package com.example.sudoku.controller;

import com.example.sudoku.dto.SudokuRequest;
import com.example.sudoku.service.SudokuService;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.http.HttpStatus;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;
import javax.validation.Valid;
import java.util.List;
import java.util.Collections;

@RestController
@RequestMapping("/api/v1/sudoku")
public class SudokuController {

    private final SudokuService sudokuService;

    @Autowired
    public SudokuController(SudokuService sudokuService) {
        this.sudokuService = sudokuService;
    }

    @PostMapping("/solve")
    public ResponseEntity<?> solveAllSudoku(@Valid @RequestBody SudokuRequest request,
                                            @RequestParam(value = "maxSolutions", defaultValue = "3") int maxSolutions) {
        try {
            List<int[][]> solutions = sudokuService.solveAll(request, maxSolutions);
            if (solutions.isEmpty()) {
                return ResponseEntity.status(HttpStatus.UNPROCESSABLE_ENTITY)
                    .body(Collections.singletonMap("error", "No solution exists for the given puzzle."));
            }
            return ResponseEntity.ok(Collections.singletonMap("solutions", solutions));
        } catch (IllegalArgumentException ex) {
            return ResponseEntity.badRequest()
                .body(Collections.singletonMap("error", ex.getMessage()));
        } catch (Exception ex) {
            return ResponseEntity.status(HttpStatus.INTERNAL_SERVER_ERROR)
                .body(Collections.singletonMap("error", "An unexpected error occurred."));
        }
    }
}
