"""Shared deterministic I/O and metric helpers."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

EPS = 1e-12


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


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
    path.write_text(json.dumps(value, indent=2, default=json_default), encoding="utf-8")


def numpy_relative_l2(candidate: np.ndarray, reference: np.ndarray) -> float:
    a = candidate.astype(np.float32, copy=False).ravel()
    b = reference.astype(np.float32, copy=False).ravel()
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + EPS))


def binary_metrics(candidate: np.ndarray, reference: np.ndarray) -> dict:
    intersection = int((candidate & reference).sum())
    union = int((candidate | reference).sum())
    denominator = int(candidate.sum()) + int(reference.sum())
    return {
        "iou": 1.0 if union == 0 else intersection / union,
        "dice": 1.0 if denominator == 0 else 2 * intersection / denominator,
    }


def boundary(mask: np.ndarray) -> np.ndarray:
    tensor = torch.from_numpy(mask.astype(np.float32))[None, None]
    eroded = -F.max_pool2d(-tensor, kernel_size=3, stride=1, padding=1)
    return (tensor - eroded)[0, 0].numpy() > 0.5


def dilate(mask: np.ndarray, tolerance: int = 2) -> np.ndarray:
    tensor = torch.from_numpy(mask.astype(np.float32))[None, None]
    return F.max_pool2d(
        tensor, kernel_size=2 * tolerance + 1, stride=1, padding=tolerance,
    )[0, 0].numpy() > 0.5


def boundary_f1(candidate: np.ndarray, reference: np.ndarray, tolerance: int = 2) -> float:
    a, b = boundary(candidate), boundary(reference)
    if not a.any() and not b.any():
        return 1.0
    if not a.any() or not b.any():
        return 0.0
    precision = float((a & dilate(b, tolerance)).sum() / a.sum())
    recall = float((b & dilate(a, tolerance)).sum() / b.sum())
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
