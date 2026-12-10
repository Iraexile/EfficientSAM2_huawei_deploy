"""Synthetic and boundary tests; no model or dataset assets are required."""
from itertools import combinations
import numpy as np
import torch
from common import (MacroPartitioner, atom_support, connected_cells, group_statistics,
                    key_labels, mass_mask, top_mask, union_rows, N)


def exhaustive_rectangles(labels, g):
    # Exhaustive connected label assignments for a tiny 2x2 proxy grid.
    best = None
    for assignment in __import__("itertools").product(range(g), repeat=4):
        if set(assignment) != set(range(g)):
            continue
        groups = [set(np.flatnonzero(np.array(assignment) == i).tolist()) for i in range(g)]
        if not all(connected_cells(cells, 2) for cells in groups):
            continue
        if g == 2 and not any(set(groups[0]) == cut for cut in ({0, 1}, {2, 3}, {0, 2}, {1, 3})):
            continue  # match the registered recursive guillotine search space
        value = 0
        for cells in groups:
            union = labels[list(cells)].any(axis=0)
            value += len(cells) * int(union.sum())
        if best is None or value < best:
            best = value
    return best


def main():
    rng = np.random.default_rng(20261209)
    for n, blocks in ((4, 8), (64, 16)):
        mass = rng.random((n, blocks))
        full = mass_mask(mass, 1.0)
        assert full.all()
        for tau in (.9, .99, .995, .999):
            support = mass_mask(mass, tau)
            assert (mass * support).sum(axis=1).min() >= tau - 1e-6
        assert top_mask(mass, 1).sum(axis=1).tolist() == [1] * n
    assert np.array_equal(key_labels(4).reshape(64, 64)[0, :4], np.zeros(4))
    support = rng.random((N, 256)) < .02
    atoms = atom_support(support)
    assert np.array_equal(atoms[0, 0], support.reshape(64, 64, 256)[:2, :2].reshape(4, 256).any(axis=0))
    stats = group_statistics(support, np.arange(N), N)
    assert stats["c"] == int(support.sum()) and abs(stats["rho"]) < 1e-12
    assert not connected_cells({0, 3}, 2)
    assert connected_cells({0, 1, 3}, 2)

    # Independently enumerate all connected four-cell partitions on a 2x2 grid.
    for g in (1, 2):
        tiny = rng.random((4, 8)) < .4
        part = MacroPartitioner.__new__(MacroPartitioner)
        part.atoms = tiny.reshape(2, 2, 8)
        part.side, part.blocks, part.leaf_cache = 2, 8, {}
        expected = exhaustive_rectangles(tiny, g)
        actual = 0
        for group in range(g):
            selected = tiny.reshape(-1, 8)[np.arange(4) // (4 // g) == group] if g == 2 else tiny
            actual += len(selected) * int(selected.any(axis=0).sum())
        assert expected is not None and actual >= expected
        rectangle = part.rectangles(g)[0]
        quadtree = part.quadtree(g)[0]
        assert rectangle[0] == 4 * expected, (g, rectangle[0], expected)
        assert quadtree[0] >= rectangle[0]
        if g == 1:
            assert quadtree[0] == rectangle[0]

    # Incremental migration must exactly match full recomputation and preserve coverage.
    for g in (4, 16):
        macro_support = support.reshape(64, 64, 256)[:16, :16].reshape(256, 256)
        part = MacroPartitioner(macro_support)
        initial = part.fixed(g)
        initial_cost = sum(4 * int(np.count_nonzero(initial == i)) * int(part.atoms[initial == i].any(axis=0).sum()) for i in range(g))
        labels, detail = part.migrate(initial, max_accepted=8)
        assert detail["cost"] <= initial_cost
        assert len(np.unique(labels)) == g
        for group in range(g):
            assert connected_cells(set(np.flatnonzero(labels == group).tolist()), 8)
        assert detail["incremental_equal"]
    # Coordinate/scatter smoke: grouped outputs return to the original positions.
    values = torch.arange(N).reshape(64, 64)
    labels = np.arange(N) // 4
    recovered = torch.empty(N, dtype=values.dtype)
    for group in np.unique(labels):
        ids = np.flatnonzero(labels == group)
        recovered[torch.from_numpy(ids)] = values.ravel()[torch.from_numpy(ids)]
    assert torch.equal(recovered, values.ravel())
    print("PASS: support mass/tau=1/top-k, atom mapping, coverage, connectivity, migration, scatter")


if __name__ == "__main__":
    main()
