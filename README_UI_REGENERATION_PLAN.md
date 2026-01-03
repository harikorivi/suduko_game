# Design Document: Sudoku Custom Entry & Solver — Reproducible HTML/JS UI

## Objective

Provide a **detailed, line-by-line design plan** for your *Sudoku Custom Entry & Solver UI* so that the full UI (HTML, CSS, JavaScript) can always be reliably **regenerated** from documentation alone.

---

## 1. UI Overview

- A single HTML page for Sudoku grid entry, manual/paste input, fast debug/copy, and solution display (with multi-solution navigation).
- Optionally, photo-based OCR grid entry (if required in future).
- All business logic, error messages, debug/copy, and solution navigation is contained in this standalone file.
- All interface is responsive, clear, and visually focused on Sudoku-solving workflow.

---

## 2. HTML Structure

- `<head>`:
  - `<meta charset="UTF-8">`
  - `<title>Sudoku Custom Entry & Solver</title>`
  - `<style>`:
      - Contains all layout and theme CSS, including:
        - Board grid
        - Text field/panel styling
        - Button, debug, and navigation bar styles
        - Responsive @media block for mobile
- `<body>`:
  - `<h2>`: Main title
  - `.container-flex`: Flex layout for grid entry/solution sections
    - `.sudoku-entry-panel`: Input, paste-from-array, clear/solve/copy/debug
    - `.sudoku-solutions`: Solution(s) display, with previous/next navigation
  - Main `<form id="sudokuForm">` includes:
    - **Sudoku entry grid**: 81 text `<input>` fields, 9x9, grid layout.
    - **Solve** and **Clear** button.
    - **Error** and **Meta** (status/result) divs.
    - **Paste/copy area**: `<textarea>` for array, populate/copy buttons.
    - Optionally: camera/image upload panel (if using OCR entry).
  - **Navigation bar** and `.sudoku-solutions` grid for showing solution panels.

---

## 3. Core CSS (high-level)

- Uses CSS **grid layout** for the board and solutions.
- `.cell`/`.mainCell` styled for classic Sudoku look; strong lines for every third grid line.
- Responsive rules for mobile/small screens.
- Highlighting for focused, solved, or low-confidence cells.

---

## 4. JavaScript Code

- Includes all logic in a `<script>` at the bottom of `<body>`, no dependencies except what you explicitly include (e.g., Tesseract/OpenCV for optional OCR).
- **Initializes 9x9 grid** with text fields (for entry and navigation).
- **Functions:**
    - `createBoard()`: sets up empty grid with all proper classes
    - `getGridFromInputs()`: reads grid (int[9][9]) from input values
    - `displaySolutions(solutions, cluesGrid)`: shows all solution(s) in .sudoku-solutions section, with navigation logic
    - `pasteBtn`/'Paste from JSON/text': parses user-pasted text or JS array into the grid
    - `debugCopyBtn`: copies current board as JS array
    - `submit` handler for solve: POST to backend API, handles/display solution(s)
    - All error/meta/debug output routed to dedicated elements
- **Event listeners:** attached to all cell/grid inputs, navigation, and error reporting

---

## 5. Algorithms

- **Grid parsing**: from UI or pasted text, always produces a valid 9x9 array (missing=0)
- **Solution display**: Always overlay clues vs. computed cells (solved cells in .solved).
- **Multi-solution navigation**: Precise previous/next UI, clear panel for each matrix.
- **Debug output**: JS request body preview, copy-as-array utility.

---

## 6. Responsiveness & UX

- Board scales gracefully on all devices (desktop, tablet, mobile).
- All actions are keyboard-accessible and degrade gracefully.
- Error messages are informative and prominent.

---

## 7. Recovery/Regeneration Instructions

- Copy the **full page content** (HTML + CSS + `<script>...</script>`) from this design or a working export.
- Never rely solely on partial backups; always regenerate with all `<script>` blocks and event logic.
- Version control (e.g., git) is recommended for all ongoing changes.
- Document all CSS classes/ids and JS functions for easy mapping to future refactors or bug fix scenarios.

---

## 8. Extensibility

- Modular code/comments: Can add OCR/camera grid, theme, or other features as UI grows
- Clean separation of UI, backend interactions, and logic.
- Any API changes or UI requirements are easy to patch into this structure.

---

**Summary:**  
This plan documents every architectural decision and UI/JS contract needed to rebuild your full Sudoku Custom Entry & Solver application, guaranteeing fast recovery and continuity, even after accidental loss, mis-edit, or advanced feature prototyping.
