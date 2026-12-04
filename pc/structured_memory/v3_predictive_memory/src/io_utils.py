"""Deterministic, LF-only evidence I/O for MVP03."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, default=json_default)
        handle.write("\n")


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_bytes(b"")
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_array(value: np.ndarray) -> str:
    return hashlib.sha256(value.tobytes(order="C")).hexdigest()


def error_metrics(candidate: np.ndarray, reference: np.ndarray) -> dict:
    a = np.asarray(candidate, dtype=np.float32)
    b = np.asarray(reference, dtype=np.float32)
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: {a.shape} != {b.shape}")
    delta = a - b
    denominator = float(np.linalg.norm(b.ravel()))
    return {
        "bitwise": bool(np.array_equal(a, b)),
        "max_absolute_error": float(np.abs(delta).max(initial=0.0)),
        "relative_l2": float(np.linalg.norm(delta.ravel()) / (denominator + 1e-12)),
        "allclose_atol_1e-6_rtol_1e-6": bool(np.allclose(a, b, atol=1e-6, rtol=1e-6)),
        "finite": bool(np.isfinite(a).all()),
    }
