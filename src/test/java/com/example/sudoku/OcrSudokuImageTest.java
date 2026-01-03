package com.example.sudoku;

import org.junit.Test;
import static org.junit.Assert.*;
import java.awt.image.BufferedImage;
import javax.imageio.ImageIO;
import java.io.File;
import java.io.IOException;

import com.example.sudoku.ocr.SudokuOcr;

public class OcrSudokuImageTest {

    @Test
    public void testDetectJUnit() {
        assertTrue("If this fails, JUnit tests are correctly discovered and executed!", false);
    }

    @Test
    public void testExtractSudokuGridFromPng() throws IOException {
        File imageFile = new File("src/resources/test_image.png");
        assertTrue(imageFile.exists());

        int[][] actual = SudokuOcr.extractGridFromImage(imageFile.getPath());

        assertNotNull(actual);
        assertEquals(9, actual.length);
        for (int i = 0; i < 9; ++i) {
            assertEquals(9, actual[i].length);
            for (int j = 0; j < 9; ++j) {
                assertTrue(actual[i][j] >= 0 && actual[i][j] <= 9);
            }
        }
        // Print out grid as visual debug
        System.out.println("Extracted Sudoku grid from test_image.png:");
        for (int i = 0; i < 9; ++i) {
            for (int j = 0; j < 9; ++j) {
                System.out.print(actual[i][j] + " ");
            }
            System.out.println();
        }
    }
}
