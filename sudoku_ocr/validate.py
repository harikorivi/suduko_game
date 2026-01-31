from __future__ import annotations
import json
import numpy as np
from typing import Iterable


def validate_grid(grid: np.ndarray) -> None:
    if not isinstance(grid, np.ndarray):
        raise TypeError("grid must be numpy array")
    if grid.shape != (9, 9):
        raise ValueError("grid must be 9x9")
    if grid.dtype.kind not in ("i", "u"):
        raise TypeError("grid dtype must be integer")
    vals = grid.ravel()
    if not np.all((vals >= 0) & (vals <= 9)):
        raise ValueError("grid values must be 0..9")


def to_flat_json(grid: np.ndarray) -> str:
    validate_grid(grid)
    flat: list[int] = [int(x) for x in grid.reshape(-1)]
    # Strict output without extra keys
    return json.dumps({"grid": flat}, separators=(",", ":"))
