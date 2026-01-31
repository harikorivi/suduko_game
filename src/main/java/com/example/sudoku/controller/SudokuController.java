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

    // OCR Grid Extraction Endpoint: GET /api/v1/sudoku/ocr?path=...
    @org.springframework.web.bind.annotation.GetMapping("/ocr")
    public ResponseEntity<?> extractGrid(@RequestParam(value = "path", required = true) String imagePath,
                                         @RequestParam(value = "includeConf", required = false, defaultValue = "true") boolean includeConf) {
        try {
            if (includeConf) {
                com.example.sudoku.ocr.SudokuOcr.OcrResult res = com.example.sudoku.ocr.SudokuOcr.extractGridAndConfFromImage(imagePath);
                java.util.Map<String, Object> map = new java.util.HashMap<>();
                map.put("grid", res.grid);
                map.put("confidences", res.confidences);
                return ResponseEntity.ok(map);
            } else {
                int[][] grid = com.example.sudoku.ocr.SudokuOcr.extractGridFromImage(imagePath);
                return ResponseEntity.ok(Collections.singletonMap("grid", grid));
            }
        } catch (Exception ex) {
            return ResponseEntity.status(HttpStatus.BAD_REQUEST)
                .body(Collections.singletonMap("error", ex.getMessage()));
        }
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
