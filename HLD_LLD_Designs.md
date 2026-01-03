## Overview
A stateless backend service that exposes a single REST endpoint to solve a standard 9×9 Sudoku puzzle. The service validates the input, runs a deterministic back‑tracking solver with constraint propagation, and returns the solved board together with metadata. The design follows a clean/hexagonal architecture to keep the API layer, business logic, and utilities loosely coupled and easily testable.

---

## High‑Level Design (HLD)

### Architecture
```
+-------------------+      +-------------------+      +-------------------+
|   HTTP Client     | ---> |   API Layer       | ---> |   Application Core|
+-------------------+      | (FastAPI)         |      | (Use‑cases)       |
                           +-------------------+      +-------------------+
                                   |                         |
                                   v                         v
                           +-------------------+      +-------------------+
                           | Validation Service|      | Solver Service    |
                           +-------------------+      +-------------------+
                                   |                         |
                                   v                         v
                           +-------------------+      +-------------------+
                           |   DTO / Models    |      |   Board Engine    |
                           +-------------------+      +-------------------+
```

* **API Layer** – FastAPI controllers that map HTTP requests to use‑case calls.
* **Validation Service** – Checks matrix size, value ranges, and initial Sudoku constraints.
* **Solver Service** – Implements a back‑tracking algorithm with forward‑checking (constraint propagation). Detects unsolvable or multiple‑solution cases.
* **DTO / Models** – Pydantic models for request, response, and error payloads.
* **Board Engine** – Internal representation of the Sudoku board (bit‑mask based for fast constraint checks).

### Key Components
| Component                | Responsibility |
|--------------------------|----------------|
| `SudokuController`       | HTTP endpoint, request parsing, response formatting |
| `SudokuValidator`        | Input validation, rule enforcement |
| `SudokuSolver`           | Core solving algorithm, uniqueness detection |
| `SudokuRequestDTO`       | Input schema (9×9 matrix) |
| `SudokuResponseDTO`      | Output schema (solution, time‑ms, uniqueness flag) |
| `ErrorResponseDTO`       | Standard error payload |
| `MetricsCollector` (optional) | Record request latency, success/failure counters |
| `Logger` (standard)      | Structured logs for observability |

### Request Flow (end‑to‑end)

1. **Client → API** – `POST /api/v1/sudoku/solve` with JSON body.
2. **API Layer** deserialises into `SudokuRequestDTO`.
3. **Controller** calls `SudokuValidator.validate(request)`.
4. If validation passes, **Controller** invokes `SudokuSolver.solve(board)`.
5. Solver returns solution, elapsed time, and a `unique` flag (or raises `NoSolutionError` / `MultipleSolutionsError`).
6. **Controller** builds `SudokuResponseDTO` and returns **200 OK**.
7. Errors are caught and mapped to appropriate HTTP status codes (`400`, `422`, `500`).

### Non‑Functional Aspects
* **Performance** – Back‑tracking with constraint propagation solves any valid 9×9 puzzle in < 5 ms on typical hardware; a hard timeout of 2 s protects against pathological inputs.
* **Scalability** – Stateless service; horizontal scaling behind a load balancer (e.g., Kubernetes Deployment) handles high concurrency.
* **Observability** – Structured JSON logs, Prometheus metrics (`request_duration_seconds`, `request_total{status}`), optional OpenTelemetry tracing.
* **Security** – Input sanitization via Pydantic, rate limiting (e.g., 60 req/min/IP via middleware), optional API‑key auth header.
* **Extensibility** – Solver implements a `SolverStrategy` interface; future algorithms (DLX, SAT) can be swapped without touching the controller.

---

## Low‑Level Design (LLD)

### Package / Folder Structure (Python / FastAPI)

```
sudoku_service/
├── app/
│   ├── __init__.py
│   ├── main.py                 # FastAPI app entry point
│   ├── api/
│   │   ├── __init__.py
│   │   └── controller.py       # SudokuController
│   ├── core/
│   │   ├── __init__.py
│   │   ├── validator.py        # SudokuValidator
│   │   ├── solver.py           # SudokuSolver (strategy pattern)
│   │   └── board.py            # BoardEngine, bit‑mask utilities
│   ├── models/
│   │   ├── __init__.py
│   │   ├── request.py          # SudokuRequestDTO
│   │   ├── response.py         # SudokuResponseDTO, ErrorResponseDTO
│   └── utils/
│       ├── __init__.py
│       └── logger.py           # Structured logger wrapper
├── tests/
│   ├── unit/
│   └── integration/
├── pyproject.toml
└── README.md
```

### Core Classes & Interfaces

#### `SudokuController` (FastAPI router)

```python
from fastapi import APIRouter, HTTPException, status
from app.models.request import SudokuRequestDTO
from app.models.response import SudokuResponseDTO, ErrorResponseDTO
from app.core.validator import SudokuValidator
from app.core.solver import SudokuSolver
import time

router = APIRouter()

@router.post(
    "/api/v1/sudoku/solve",
    response_model=SudokuResponseDTO,
    responses={
        400: {"model": ErrorResponseDTO},
        422: {"model": ErrorResponseDTO},
        500: {"model": ErrorResponseDTO},
    },
)
async def solve_sudoku(request: SudokuRequestDTO):
    # 1️⃣ Validation
    try:
        SudokuValidator.validate(request)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        )

    # 2️⃣ Solving
    start = time.perf_counter()
    try:
        solution, unique = SudokuSolver.solve(request.grid)
    except SudokuSolver.NoSolutionError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        )
    except SudokuSolver.MultipleSolutionsError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        )
    elapsed_ms = int((time.perf_counter() - start) * 1000)

    # 3️⃣ Response
    return SudokuResponseDTO(
        solution=solution,
        time_ms=elapsed_ms,
        unique=unique,
    )
```

#### `SudokuValidator`

```python
class SudokuValidator:
    @staticmethod
    def validate(request: SudokuRequestDTO) -> None:
        grid = request.grid
        if len(grid) != 9:
            raise ValueError("Grid must have exactly 9 rows.")
        for row in grid:
            if len(row) != 9:
                raise ValueError("Each row must contain exactly 9 numbers.")
            for cell in row:
                if not (0 <= cell <= 9):
                    raise ValueError("Cell values must be between 0 and 9.")
        # Check initial constraints
        board = BoardEngine.from_grid(grid)
        if not board.is_valid_initial_state():
            raise ValueError("Initial grid violates Sudoku rules.")
```

#### `SudokuSolver`

```python
class SudokuSolver:
    class NoSolutionError(RuntimeError):
        pass

    class MultipleSolutionsError(RuntimeError):
        pass

    @staticmethod
    def solve(grid: List[List[int]]) -> Tuple[List[List[int]], bool]:
        board = BoardEngine.from_grid(grid)
        solutions = []
        board.backtrack(solutions, limit=2)   # stop after 2 solutions
        if not solutions:
            raise SudokuSolver.NoSolutionError("Puzzle is unsolvable.")
        if len(solutions) > 1:
            raise SudokuSolver.MultipleSolutionsError(
                "Puzzle has multiple valid solutions."
            )
        return solutions[0].to_grid(), True
```

#### `BoardEngine`

* Represents board using 9×9 array of bit‑masks (possible digits).  
* Provides:
  * `from_grid(grid) → BoardEngine`
  * `is_valid_initial_state() → bool`
  * `backtrack(solutions, limit)` – recursive DFS with forward‑checking.
  * `to_grid() → List[List[int]]`

### DTOs (Pydantic)

```python
# request.py
from pydantic import BaseModel, conlist, validator
from typing import List

class SudokuRequestDTO(BaseModel):
    grid: conlist(conlist(int, min_items=9, max_items=9), min_items=9, max_items=9)

# response.py
class SudokuResponseDTO(BaseModel):
    solution: List[List[int]]
    time_ms: int
    unique: bool

class ErrorResponseDTO(BaseModel):
    error: str
```

### Error Propagation
* Validation errors → `ValueError` → HTTP 400.
* Solver raises custom exceptions → HTTP 422.
* Unexpected exceptions are caught by FastAPI’s default handler → HTTP 500 with generic message.

### Configuration
* `app/config.py` – timeout (2 s), rate‑limit thresholds, logging level.
* `uvicorn` run command with `--workers` to utilize multiple CPU cores.

---

## API Specification

| Element | Detail |
|---------|--------|
| **Method** | `POST` |
| **URL** | `/api/v1/sudoku/solve` |
| **Headers** | `Content-Type: application/json`<br>`Accept: application/json` |
| **Request Body** | `SudokuRequestDTO` (9×9 integer matrix, 0 = empty) |
| **Success Response** | `200 OK` – `SudokuResponseDTO` |
| **Error Responses** | `400 Bad Request` – `ErrorResponseDTO` (validation failures)<br>`422 Unprocessable Entity` – `ErrorResponseDTO` (unsolvable or multiple solutions)<br>`500 Internal Server Error` – `ErrorResponseDTO` (unexpected) |

### Request JSON Schema (excerpt)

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
          "type": "integer",
          "minimum": 0,
          "maximum": 9
        }
      }
    }
  },
  "additionalProperties": false
}
```

### Success Response JSON Schema

```json
{
  "$schema": "http://json-schema.org/draft-07/schema#",
  "title": "SudokuSolveResponse",
  "type": "object",
  "required": ["solution", "time_ms", "unique"],
  "properties": {
    "solution": {
      "type": "array",
      "minItems": 9,
      "maxItems": 9,
      "items": {
        "type": "array",
        "minItems": 9,
        "maxItems": 9,
        "items": { "type": "integer", "minimum": 1, "maximum": 9 }
      }
    },
    "time_ms": { "type": "integer", "minimum": 0 },
    "unique": { "type": "boolean" }
  },
  "additionalProperties": false
}
```

### Error Response JSON Schema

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

### Example Request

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

### Example Success Response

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
  ],
  "time_ms": 3,
  "unique": true
}
```

---

## Mermaid Diagrams

### Architecture / Component Diagram

```mermaid
graph TD
    Client[Client] -->|HTTP POST| API[FastAPI Router]
    API --> Validator[SudokuValidator]
    API --> Solver[SudokuSolver]
    Validator --> BoardEngine[BoardEngine (bit‑mask)]
    Solver --> BoardEngine
    Solver --> Metrics[MetricsCollector]
    API --> Logger[Logger]
    API --> Response[SudokuResponseDTO]
```

### Sequence Diagram (Request Flow)

```mermaid
sequenceDiagram
    participant C as Client
    participant A as FastAPI (Controller)
    participant V as SudokuValidator
    participant S as SudokuSolver
    participant B as BoardEngine
    C->>A: POST /api/v1/sudoku/solve (JSON)
    A->>V: validate(request)
    V->>B: build board & check constraints
    B-->>V: valid / invalid
    V-->>A: validation result
    A->>S: solve(board)
    S->>B: backtrack search (limit=2)
    B-->>S: solution(s)
    S-->>A: solution + uniqueness flag
    A-->>C: 200 OK (solution JSON)
```

### Class Diagram (LLD)

```mermaid
classDiagram
    class SudokuController {
        +solve_sudoku(request: SudokuRequestDTO) : SudokuResponseDTO
    }
    class SudokuValidator {
        +validate(request: SudokuRequestDTO) : None
    }
    class SudokuSolver {
        +solve(grid: List[List[int]]) : (List[List[int]], bool)
        class NoSolutionError
        class MultipleSolutionsError
    }
    class BoardEngine {
        +from_grid(grid) : BoardEngine
        +is_valid_initial_state() : bool
        +backtrack(solutions, limit) : None
        +to_grid() : List[List[int]]
    }
    class SudokuRequestDTO {
        -grid: List[List[int]]
    }
    class SudokuResponseDTO {
        -solution: List[List[int]]
        -time_ms: int
        -unique: bool
    }
    class ErrorResponseDTO {
        -error: str
    }

    SudokuController --> SudokuValidator : uses
    SudokuController --> SudokuSolver : uses
    SudokuValidator --> BoardEngine : uses
    SudokuSolver --> BoardEngine : uses
    SudokuController --> SudokuRequestDTO : receives
    SudokuController --> SudokuResponseDTO : returns
    SudokuController --> ErrorResponseDTO : returns on error
```

---

## Implementation Readiness

* **Folder layout** above matches typical FastAPI projects; `uvicorn app.main:app --host 0.0.0.0 --port 8080 --workers 4` starts the service.
* **Design patterns** – Service layer (`SudokuValidator`, `SudokuSolver`), Strategy (different solving algorithms), Dependency Injection (FastAPI’s `Depends` can inject logger/metrics).
* **Extension points**
  * Add `SolverStrategy` interface to support DLX or SAT‑based solvers.
  * Expand `BoardEngine` to handle variable board sizes (e.g., 4×4, 16×16) by parameterizing dimension.
  * Plug in authentication middleware (API‑key, OAuth) without touching core logic.
  * Persist request/solution pairs in a lightweight in‑memory store (Redis) for analytics or “history” feature.
  * Expose Prometheus metrics endpoint (`/metrics`) via `prometheus_fastapi_instrumentator`.

With the design, folder structure, and detailed diagrams, a developer can start coding the service immediately.