# Sudoku Solver REST API Design

## Overview
A stateless HTTP API that receives a 9×9 Sudoku puzzle, validates the input, solves the puzzle with 100 % accuracy, and returns the solved grid. The solver assumes the puzzle has a unique solution; otherwise it returns an error.

---

## Endpoint

| Method | Path                     | Description                     |
|--------|--------------------------|---------------------------------|
| POST   | `/api/v1/sudoku/solve`   | Solve a Sudoku puzzle           |

---

## Request

### HTTP Headers
- `Content-Type: application/json`
- `Accept: application/json`

### Body (JSON)

```json
{
  "grid": [
    [5,3,0,0,7,0,0,0,0],
    [6,0,0,1,9,5,0,0,0],
    [0,9,8,0,0,0,0,6,0],
    [8,0,0,0,6,0,0,0,3],
    [4,0,0,8,0,3,0,0,1],
    [7,0,0,0,2,0,0,0,6],
    [0,6,0,0,0,0,2,8,0],
    [0,0,0,4,1,9,0,0,5],
    [0,0,0,0,8,0,0,7,9]
  ]
}
```

- **`grid`** – A two‑dimensional array (9 rows, each containing 9 integers).  
  - Empty cells are represented by `0` (or `null`).  
  - Allowed values: integers `1`‑`9` or `0`/`null` for blanks.

#### JSON Schema (Draft)

```json
{
  "$schema": "http://json-schema.org/draft-07/schema#",
  "title": "SudokuSolveRequest",
  "type": "object",
  "required": ["grid"],
  "properties": {
    "grid": {
      "type": "array",
      "minItems": 9,
      "maxItems": 9,
      "items": {
        "type": "array",
        "minItems": 9,
        "maxItems": 9,
        "items": {
          "anyOf": [
            { "type": "integer", "minimum": 0, "maximum": 9 },
            { "type": "null" }
          ]
        }
      }
    }
  },
  "additionalProperties": false
}
```

---

## Response

### Success (200 OK)

```json
{
  "solution": [
    [5,3,4,6,7,8,9,1,2],
    [6,7,2,1,9,5,3,4,8],
    [1,9,8,3,4,2,5,6,7],
    [8,5,9,7,6,1,4,2,3],
    [4,2,6,8,5,3,7,9,1],
    [7,1,3,9,2,4,8,5,6],
    [9,6,1,5,3,7,2,8,4],
    [2,8,7,4,1,9,6,3,5],
    [3,4,5,2,8,6,1,7,9]
  ]
}
```

- **`solution`** – The fully solved 9×9 grid, same format as the request (`0`/`null` never appear).

### Error Responses

| Status | Condition | Body Example |
|--------|-----------|--------------|
| **400 Bad Request** | Input validation fails (wrong size, illegal values, rule violations) | ```json { "error": "Invalid grid: must be 9×9 with values 0‑9." } ``` |
| **422 Unprocessable Entity** | Puzzle is unsolvable or has multiple solutions | ```json { "error": "Puzzle is unsolvable or does not have a unique solution." } ``` |
| **500 Internal Server Error** | Unexpected server error | ```json { "error": "An unexpected error occurred." } ``` |

#### JSON Schema for Error (Draft)

```json
{
  "$schema": "http://json-schema.org/draft-07/schema#",
  "title": "SudokuErrorResponse",
  "type": "object",
  "required": ["error"],
  "properties": {
    "error": { "type": "string" }
  },
  "additionalProperties": false
}
```

---

## Input Validation Rules

1. **Structure** – Must be a 9×9 array.
2. **Cell Values** – Each cell must be an integer `0`‑`9` or `null`. `0`/`null` denotes an empty cell.
3. **Row/Column/Sub‑grid Consistency** – No duplicate non‑zero numbers in any row, column, or 3×3 sub‑grid.
4. **Uniqueness Assumption** – The puzzle is expected to have exactly one solution. If the solver detects zero or multiple solutions, it returns **422**.

If any rule is violated, the API returns **400** with a descriptive error message.

---

## HTTP Status Codes Summary

| Code | Meaning |
|------|---------|
| 200  | Puzzle solved successfully |
| 400  | Bad request – malformed JSON, wrong dimensions, illegal values, or rule violation |
| 422  | Valid request but puzzle cannot be solved uniquely |
| 500  | Server‑side failure |

---

## Constraints & Assumptions

- **Unique Solution** – The API assumes the supplied puzzle has a single solution. Ambiguous puzzles are rejected with 422.
- **Stateless** – No session or persistence; each request is independent.
- **Thread‑Safe** – Solver implementation must be safe for concurrent invocations.
- **Performance** – Solving a standard 9×9 Sudoku with a back‑tracking algorithm typically completes in < 5 ms on modern hardware. The API should enforce a reasonable timeout (e.g., 2 seconds) to guard against pathological inputs.
- **Rate Limiting** – Optional but recommended (e.g., 60 requests/min per IP) to protect against abuse.

---

## Performance Considerations

- **Algorithm** – Use an efficient back‑tracking solver with constraint propagation (e.g., dancing links / exact cover) to guarantee sub‑millisecond solve times.
- **Memory** – Minimal; only the 81‑cell grid plus recursion stack.
- **Scalability** – Stateless design allows horizontal scaling behind a load balancer.
- **Caching** – Not required because each puzzle is unique, but could cache recent solutions keyed by a hash of the input grid.

---

*Document generated on 2026‑01‑02.*
