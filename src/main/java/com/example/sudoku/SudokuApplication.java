package com.example.sudoku;

import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;
import org.springframework.scheduling.annotation.EnableScheduling;

/**
 * Entry point for the Sudoku Solver Service.
 */
@SpringBootApplication(scanBasePackages = {"com.example.sudoku", "com.example.fileshare"})
@EnableScheduling
public class SudokuApplication {

    public static void main(String[] args) {
        SpringApplication.run(SudokuApplication.class, args);
    }
}
