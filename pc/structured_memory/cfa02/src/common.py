"""Deterministic support, grouping and dynamic-programming primitives for CFA-02."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "cfa00"))
sys.path.insert(0, str(HERE.parent.parent / "cat01" / "runtime_support"))
import replay as cfa
sys.path.insert(0, str(HERE.parent.parent / "v3_layer_sensitivity" / "src"))

N = 4096
TOKEN_IDS = np.arange(N)
YX = np.column_stack((TOKEN_IDS // 64, TOKEN_IDS % 64))
THRESHOLDS = (.90, .95, .97, .98, .99, .995, .999, 1.0)
SPATIAL_TAUS = (.95, .99, .995, .999)
B_TAUS = (.99, .995, .999)
KEY_SIZES = (2, 4, 8, 16)
POPCOUNT8 = np.array([int(i).bit_count() for i in range(256)], dtype=np.uint8)


def sha(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def dump(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def tau_name(tau: float) -> str:
    return f"{tau:.3f}"


def key_labels(size: int) -> np.ndarray:
    side = 64 // size
    return (YX[:, 0] // size) * side + YX[:, 1] // size


def block_mass(p: np.ndarray, size: int) -> np.ndarray:
    side = 64 // size
    return p.reshape(len(p), side, size, side, size).sum(axis=(2, 4)).reshape(len(p), side * side)


def mass_mask(mass: np.ndarray, tau: float) -> np.ndarray:
    if tau == 1.0:
        return np.ones(mass.shape, dtype=bool)
    order = np.argsort(-mass, axis=1, kind="stable")
    cumulative = np.take_along_axis(mass, order, axis=1).cumsum(axis=1)
    active = np.column_stack((np.ones(len(mass), dtype=bool), cumulative[:, :-1] < tau))
    result = np.empty_like(active)
    np.put_along_axis(result, order, active, axis=1)
    return result


def top_mask(mass: np.ndarray, count: int) -> np.ndarray:
    order = np.argsort(-mass, axis=1, kind="stable")
    result = np.zeros(mass.shape, dtype=bool)
    np.put_along_axis(result, order[:, :count], True, axis=1)
    return result


def attention_for_state(q, k, v, mode, pointers=None):
    return sdpa(q, k, v, dropout_p=0), q.new_empty((0, 0)) if pointers is not None else None


def packed(support: np.ndarray) -> np.ndarray:
    return np.packbits(support, axis=-1, bitorder="little")


def unpacked(bits: np.ndarray, blocks: int) -> np.ndarray:
    return np.unpackbits(bits, axis=-1, count=blocks, bitorder="little").astype(bool)


def union_rows(support: np.ndarray, labels: np.ndarray, groups: int) -> np.ndarray:
    result = np.zeros((groups, support.shape[1]), dtype=bool)
    np.logical_or.at(result, labels, support)
    return result


def intersection_rows(support: np.ndarray, labels: np.ndarray, groups: int) -> np.ndarray:
    result = np.ones((groups, support.shape[1]), dtype=bool)
    np.logical_and.at(result, labels, support)
    return result


def grid_labels(height: int, width: int) -> np.ndarray:
    gy, gx = YX[:, 0] // height, YX[:, 1] // width
    return gy * (64 // width) + gx


def group_statistics(support: np.ndarray, labels: np.ndarray, groups: int) -> dict:
    union = union_rows(support, labels, groups)
    inter = intersection_rows(support, labels, groups)
    sizes = np.bincount(labels, minlength=groups)
    per_query = support.sum(axis=1)
    c_by_group = sizes * union.sum(axis=1)
    c = int(c_by_group.sum())
    return dict(c=c, union=union.sum(axis=1), intersection=inter.sum(axis=1),
                sizes=sizes, c_by_group=c_by_group, per_query=per_query,
                ratio=c / (N * support.shape[1]),
                rho=c / max(1, int(per_query.sum())) - 1,
                logical_tokens=c * 16)


def pair_sample(left: np.ndarray, right: np.ndarray, support: np.ndarray,
                mass: np.ndarray) -> dict:
    a, b = support[left], support[right]
    union = np.logical_or(a, b).sum(axis=1)
    inter = np.logical_and(a, b)
    inter_n = inter.sum(axis=1)
    common_left = (mass[left] * inter).sum(axis=1)
    common_right = (mass[right] * inter).sum(axis=1)
    return dict(jaccard=inter_n / np.maximum(1, union), common_left=common_left,
                common_right=common_right, union=union, intersection=inter_n)


def direction_pairs(direction: str, distance: int) -> tuple[np.ndarray, np.ndarray]:
    if direction == "horizontal":
        delta = (0, distance)
    elif direction == "vertical":
        delta = (distance, 0)
    elif direction == "diag_down":
        delta = (distance, distance)
    elif direction == "diag_up":
        delta = (-distance, distance)
    else:
        raise ValueError(direction)
    dy, dx = delta
    y0, y1 = max(0, -dy), min(64, 64 - dy)
    x0, x1 = max(0, -dx), min(64, 64 - dx)
    yy, xx = np.meshgrid(np.arange(y0, y1), np.arange(x0, x1), indexing="ij")
    left = (yy * 64 + xx).ravel()
    right = ((yy + dy) * 64 + xx + dx).ravel()
    return left, right


def atom_support(support: np.ndarray, atom: int = 2) -> np.ndarray:
    side = int(np.sqrt(len(support))) // atom
    # Query order is y,x; each atom stores the union of its original queries.
    return support.reshape(side, atom, side, atom, support.shape[1]).transpose(0, 2, 1, 3, 4).reshape(
        side, side, atom * atom, support.shape[1]).any(axis=2)


def connected_cells(cells: set[int], side: int) -> bool:
    if not cells:
        return False
    seen = {next(iter(cells))}
    todo = list(seen)
    while todo:
        cell = todo.pop()
        y, x = divmod(cell, side)
        for other, valid in ((cell - 1, x > 0), (cell + 1, x < side - 1),
                             (cell - side, y > 0), (cell + side, y < side - 1)):
            if valid and other in cells and other not in seen:
                seen.add(other)
                todo.append(other)
    return len(seen) == len(cells)


class MacroPartitioner:
    """Optimal recursive proxy partitions and deterministic connected migration."""
    def __init__(self, support: np.ndarray):
        self.atoms = atom_support(support)
        self.side = self.atoms.shape[0]
        assert self.side == 8
        self.blocks = support.shape[1]
        self.leaf_cache: dict[tuple[int, int, int, int], tuple[int, np.ndarray]] = {}

    def leaf(self, y0: int, y1: int, x0: int, x1: int):
        key = (y0, y1, x0, x1)
        if key not in self.leaf_cache:
            union = self.atoms[y0:y1, x0:x1].reshape(-1, self.blocks).any(axis=0)
            nq = (y1 - y0) * (x1 - x0) * 4
            self.leaf_cache[key] = (nq * int(union.sum()), union)
        return self.leaf_cache[key]

    def fixed(self, g: int) -> np.ndarray:
        if g == 1:
            return np.zeros((8, 8), dtype=np.int16)
        grid = 2 if g == 4 else 4 if g == 16 else None
        if grid is None:
            raise ValueError(g)
        width = 8 // grid
        yy, xx = np.meshgrid(np.arange(8), np.arange(8), indexing="ij")
        return ((yy // width) * grid + xx // width).astype(np.int16)

    def quadtree(self, gmax: int = 16):
        cache: dict[tuple[int, int, int, int, int], tuple[int, np.ndarray]] = {}

        def solve(y0, y1, x0, x1, g):
            key = (y0, y1, x0, x1, g)
            if key in cache:
                return cache[key]
            leaf = self.leaf(y0, y1, x0, x1)[0]
            if g == 1:
                result = (leaf, np.full((self.side, self.side), -1, dtype=np.int16))
                result[1][y0:y1, x0:x1] = 0
                cache[key] = result
                return result
            if (y1 - y0) % 2 or (x1 - x0) % 2 or (y1 - y0) * (x1 - x0) < g:
                return (10**18, None)
            ym, xm = (y0 + y1) // 2, (x0 + x1) // 2
            boxes = ((y0, ym, x0, xm), (y0, ym, xm, x1),
                     (ym, y1, x0, xm), (ym, y1, xm, x1))
            best = (10**18, None)
            for a in range(1, g - 2):
                for b in range(1, g - a - 1):
                    for c in range(1, g - a - b):
                        d = g - a - b - c
                        parts = [solve(*box, ng) for box, ng in zip(boxes, (a, b, c, d))]
                        if any(part[1] is None for part in parts):
                            continue
                        value = sum(part[0] for part in parts)
                        labels = np.full((self.side, self.side), -1, dtype=np.int16)
                        offset = 0
                        for box, part in zip(boxes, parts):
                            by0, by1, bx0, bx1 = box
                            labels[by0:by1, bx0:bx1] = part[1][by0:by1, bx0:bx1] + offset
                            offset += int(part[1].max()) + 1
                        if value < best[0]:
                            best = (value, labels)
            cache[key] = best
            return best

        return solve(0, self.side, 0, self.side, gmax), cache

    def rectangles(self, gmax: int = 16):
        cache: dict[tuple[int, int, int, int, int], tuple[int, np.ndarray]] = {}

        def solve(y0, y1, x0, x1, g):
            key = (y0, y1, x0, x1, g)
            if key in cache:
                return cache[key]
            leaf = self.leaf(y0, y1, x0, x1)[0]
            if g == 1:
                labels = np.full((self.side, self.side), -1, dtype=np.int16)
                labels[y0:y1, x0:x1] = 0
                result = (leaf, labels)
            elif (y1 - y0) * (x1 - x0) < g:
                result = (10**18, None)
            else:
                best = (10**18, None)
                cuts = [("h", cut) for cut in range(y0 + 1, y1)]
                cuts += [("v", cut) for cut in range(x0 + 1, x1)]
                for axis, cut in cuts:
                    boxes = ((y0, cut, x0, x1), (cut, y1, x0, x1)) if axis == "h" else (
                        (y0, y1, x0, cut), (y0, y1, cut, x1))
                    for a in range(1, g):
                        b = g - a
                        left, right = solve(*boxes[0], a), solve(*boxes[1], b)
                        if left[1] is None or right[1] is None:
                            continue
                        value = left[0] + right[0]
                        if value < best[0]:
                            labels = np.full((self.side, self.side), -1, dtype=np.int16)
                            for box, part, offset in zip(boxes, (left, right), (0, a)):
                                by0, by1, bx0, bx1 = box
                                labels[by0:by1, bx0:bx1] = part[1][by0:by1, bx0:bx1] + offset
                            best = (value, labels)
                result = best
            cache[key] = result
            return result

        return solve(0, self.side, 0, self.side, gmax), cache

    def relabel(self, labels: np.ndarray) -> np.ndarray:
        values = sorted(set(labels.ravel().tolist()))
        mapping = {value: i for i, value in enumerate(values)}
        return np.vectorize(mapping.__getitem__, otypes=[np.int16])(labels)

    def migrate(self, initial: np.ndarray, max_accepted: int = 640):
        labels = self.relabel(initial.copy())
        g = len(np.unique(labels))
        counts = np.zeros((g, self.blocks), dtype=np.int16)
        for group in range(g):
            counts[group] = self.atoms[labels == group].sum(axis=0)
        accepted = 0
        evaluated = 0
        first_check = None
        while accepted < max_accepted:
            best = None
            for cell in range(64):
                y, x = divmod(cell, 8)
                source = int(labels[y, x])
                targets = []
                for other, valid in ((cell - 1, x > 0), (cell + 1, x < 7),
                                     (cell - 8, y > 0), (cell + 8, y < 7)):
                    if valid:
                        target = int(labels.ravel()[other])
                        if target != source:
                            targets.append(target)
                for target in sorted(set(targets)):
                    if np.count_nonzero(labels == source) <= 1:
                        continue
                    evaluated += 1
                    bits = self.atoms[y, x]
                    nsource = int(np.count_nonzero(labels == source))
                    ntarget = int(np.count_nonzero(labels == target))
                    old = int(nsource * (counts[source] > 0).sum() + ntarget * (counts[target] > 0).sum())
                    new_source = counts[source] - bits
                    new_target = counts[target] + bits
                    new = int((nsource - 1) * (new_source > 0).sum() + (ntarget + 1) * (new_target > 0).sum())
                    delta = 4 * (new - old)
                    candidate = (delta, source, target, cell)
                    if delta < 0 and (best is None or candidate < best):
                        best = candidate
            if best is None:
                break
            delta, source, target, cell = best
            y, x = divmod(cell, 8)
            old_labels = labels.copy()
            labels[y, x] = target
            if not connected_cells(set(np.flatnonzero(labels == source).tolist()), 8):
                labels = old_labels
                # Mark this exact move as forbidden by temporarily excluding it.
                # Re-evaluate all alternatives deterministically.
                best_alt = None
                for alt_cell in range(64):
                    ay, ax = divmod(alt_cell, 8)
                    alt_source = int(labels[ay, ax])
                    for other, valid in ((alt_cell - 1, ax > 0), (alt_cell + 1, ax < 7),
                                         (alt_cell - 8, ay > 0), (alt_cell + 8, ay < 7)):
                        if not valid:
                            continue
                        alt_target = int(labels.ravel()[other])
                        if alt_target == alt_source or np.count_nonzero(labels == alt_source) <= 1:
                            continue
                        trial = labels.copy()
                        trial[ay, ax] = alt_target
                        if not connected_cells(set(np.flatnonzero(trial == alt_source).tolist()), 8):
                            continue
                        bits = self.atoms[ay, ax]
                        ns = int(np.count_nonzero(labels == alt_source))
                        nt = int(np.count_nonzero(labels == alt_target))
                        old = int(ns * (counts[alt_source] > 0).sum() + nt * (counts[alt_target] > 0).sum())
                        new = int((ns - 1) * ((counts[alt_source] - bits) > 0).sum() +
                                  (nt + 1) * ((counts[alt_target] + bits) > 0).sum())
                        candidate = (4 * (new - old), alt_source, alt_target, alt_cell)
                        if candidate[0] < 0 and (best_alt is None or candidate < best_alt):
                            best_alt = candidate
                if best_alt is None:
                    break
                delta, source, target, cell = best_alt
                y, x = divmod(cell, 8)
                labels[y, x] = target
            bits = self.atoms[y, x]
            counts[source] -= bits
            counts[target] += bits
            accepted += 1
            if first_check is None:
                rebuilt = np.zeros_like(counts)
                for group in range(g):
                    rebuilt[group] = self.atoms[labels == group].sum(axis=0)
                assert np.array_equal(rebuilt, counts)
                first_check = True
        rebuilt = np.zeros_like(counts)
        for group in range(g):
            rebuilt[group] = self.atoms[labels == group].sum(axis=0)
        assert np.array_equal(rebuilt, counts)
        cost = sum(4 * int(np.count_nonzero(labels == group)) * int((counts[group] > 0).sum())
                   for group in range(g))
        return labels, dict(accepted=accepted, evaluated=evaluated,
                            reason="limit" if accepted == max_accepted else "no_strict_improvement",
                            incremental_equal=True, first_move_equal=bool(first_check), cost=cost)


def labels_to_query(labels_by_macro: np.ndarray) -> np.ndarray:
    """Map [4,8,4,8] macro-y,cell-y,macro-x,cell-x to original row-major IDs."""
    result = np.empty(N, dtype=np.int16)
    for my in range(4):
        for mx in range(4):
            local = labels_by_macro[my, :, mx, :]
            q = (np.arange(16)[:, None] // 2 + my * 16) * 64 + (np.arange(16)[None, :] % 16 + mx * 16)
            # Explicit cell mapping avoids ambiguous reshape order.
            for cy in range(8):
                for cx in range(8):
                    for ay in range(2):
                        for ax in range(2):
                            qy, qx = my * 16 + cy * 2 + ay, mx * 16 + cx * 2 + ax
                            result[qy * 64 + qx] = local[cy, cx]
    return result


def expand_macro_labels(macro_labels: dict[tuple[int, int], np.ndarray]) -> np.ndarray:
    out = np.empty((4, 8, 4, 8), dtype=np.int16)
    offset = 0
    for my in range(4):
        for mx in range(4):
            labels = macro_labels[my, mx]
            out[my, :, mx, :] = labels + offset
            offset += int(labels.max()) + 1
    return labels_to_query(out)
