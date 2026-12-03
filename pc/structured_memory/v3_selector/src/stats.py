"""Dependency-free descriptive statistics and spatial set metrics."""
from __future__ import annotations

import numpy as np

from .block_selection import TOKEN_TO_BLOCK


def rankdata(values) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    sorted_values = values[order]
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and sorted_values[end] == sorted_values[start]:
            end += 1
        ranks[order[start:end]] = (start + end - 1) / 2.0 + 1.0
        start = end
    return ranks


def pearson(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def spearman(x, y):
    return pearson(rankdata(x), rankdata(y))


def jaccard(a, b) -> float:
    a = set(np.asarray(a).tolist())
    b = set(np.asarray(b).tolist())
    union = len(a | b)
    return len(a & b) / union if union else 1.0


def connected_components_4(block_ids) -> int:
    remaining = set(np.asarray(block_ids).tolist())
    count = 0
    while remaining:
        count += 1
        stack = [remaining.pop()]
        while stack:
            block = stack.pop()
            y, x = divmod(block, 16)
            neighbors = []
            if y > 0:
                neighbors.append(block - 16)
            if y < 15:
                neighbors.append(block + 16)
            if x > 0:
                neighbors.append(block - 1)
            if x < 15:
                neighbors.append(block + 1)
            for neighbor in neighbors:
                if neighbor in remaining:
                    remaining.remove(neighbor)
                    stack.append(neighbor)
    return count


def normalized_block_entropy(token_indices) -> float:
    counts = np.bincount(TOKEN_TO_BLOCK[np.asarray(token_indices)], minlength=256).astype(np.float64)
    probabilities = counts[counts > 0] / counts.sum()
    entropy = -(probabilities * np.log(probabilities)).sum()
    return float(entropy / np.log(256))


def spatial_metrics(prior, token_indices, block_ids=None) -> dict:
    selected = np.zeros(4096, dtype=bool)
    selected[np.asarray(token_indices, dtype=np.int64)] = True
    foreground = prior.mask_binary.reshape(-1)
    boundary = prior.boundary.reshape(-1)
    fg_total = int(foreground.sum())
    boundary_total = int(boundary.sum())
    selected_count = int(selected.sum())
    return {
        "selected_block_foreground_coverage": float(prior.coverage[block_ids].mean()) if block_ids is not None and len(block_ids) else None,
        "foreground_token_recall": float((selected & foreground).sum() / fg_total) if fg_total else None,
        "selected_background_token_fraction": float((selected & ~foreground).sum() / selected_count) if selected_count else None,
        "boundary_token_coverage": float((selected & boundary).sum() / boundary_total) if boundary_total else None,
        "selected_block_connected_components": connected_components_4(block_ids) if block_ids is not None else None,
    }


def importance_summary(prior, o1, o2, token_mass, distance) -> dict:
    from .block_selection import select_token_mass

    top_tokens = select_token_mass(token_mass, 1024)
    result = {
        "o1_o2_spearman": spearman(o1, o2),
        "o1_negative_distance_spearman": None if prior.foreground_empty else spearman(o1, -distance),
        "o2_negative_distance_spearman": None if prior.foreground_empty else spearman(o2, -distance),
        "top25_token_touched_block_ratio": len(np.unique(TOKEN_TO_BLOCK[top_tokens])) / 256,
        "top25_token_block_entropy_normalized": normalized_block_entropy(top_tokens),
    }
    foreground = prior.mask_binary.reshape(-1)
    boundary = prior.boundary.reshape(-1)
    for name, scores in (("o1", o1), ("o2", o2)):
        order = np.lexsort((np.arange(256), -np.asarray(scores)))[:64]
        selected = np.zeros(4096, dtype=bool)
        from .block_selection import indices_from_blocks
        selected[indices_from_blocks(order)] = True
        result[f"{name}_top64_foreground_fraction"] = float((selected & foreground).sum() / selected.sum())
        result[f"{name}_top64_boundary_fraction"] = float((selected & boundary).sum() / selected.sum())
        result[f"{name}_top64_background_nonboundary_fraction"] = float((selected & ~foreground & ~boundary).sum() / selected.sum())
    return result
