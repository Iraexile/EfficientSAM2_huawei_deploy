"""CPU/NumPy CASM mathematical prototype. No model or vendor mutations."""
import numpy as np

GRAY = [i ^ (i >> 1) for i in range(16) if i ^ (i >> 1)]

def signatures(masks):
    masks = np.asarray(masks, dtype=bool)
    assert masks.shape == (4, 4096)
    return (masks.T.astype(np.uint8) @ (1 << np.arange(4, dtype=np.uint8)))

def counting_layout(keys, groups):
    """Stable linear counting placement, no comparison sort."""
    count = np.bincount(keys, minlength=groups)
    offsets = np.r_[0, np.cumsum(count)]
    cursor = offsets[:-1].copy()
    result = np.empty(len(keys), dtype=np.int32)
    for token, group in enumerate(keys):
        result[cursor[group]] = token
        cursor[group] += 1
    return result, offsets

def layouts(masks):
    sig = signatures(masks)
    union = np.flatnonzero(sig).astype(np.int32)
    result = {'A_dense': np.arange(4096, dtype=np.int32), 'B_union': union}
    for w in (4, 8, 16):
        ids = np.arange(4096)
        keys = (ids // 64 // w) * (64 // w) + (ids % 64 // w)
        order, _ = counting_layout(keys, (64 // w)**2)
        result[f'C_window{w}'] = order[sig[order] != 0]
    binary, offsets = counting_layout(sig, 16)
    result['D_binary'] = binary[offsets[1]:]
    result['E_gray'] = np.concatenate([binary[offsets[s]:offsets[s+1]] for s in GRAY])
    # F is intentionally duplicated, with a separate layer ownership channel.
    result['F_per_layer'] = np.concatenate([np.flatnonzero(m) for m in masks]).astype(np.int32)
    return result

def intervals(selected):
    selected = np.asarray(selected, dtype=bool)
    edges = np.diff(np.r_[False, selected, False].astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    lengths = np.flatnonzero(edges == -1) - starts
    return starts, lengths

def restore_ids(order, mask):
    physical = order[mask[order]]
    # Original order via inverse-map linear scan, not comparison sorting.
    inverse = np.full(4096, -1, dtype=np.int32)
    inverse[physical] = np.arange(len(physical))
    original_ids = np.flatnonzero(inverse >= 0)
    return physical, inverse[original_ids]

def cycle_cost(order):
    route = [0] + list(order) + [0]
    return sum((int(a) ^ int(b)).bit_count() for a,b in zip(route,route[1:]))

def optimal_cycle(groups):
    """Held-Karp, fixed external zero anchor, O(k^2 2^k), O(k 2^k)."""
    groups = list(groups)
    k = len(groups)
    if not k:
        return 0, []
    dist = np.array([[(a^b).bit_count() for b in groups] for a in groups], dtype=np.int16)
    dp = np.full((1 << k, k), 1000, dtype=np.int16)
    parent = np.full((1 << k, k), -1, dtype=np.int8)
    for j,g in enumerate(groups):
        dp[1 << j,j] = g.bit_count()
    for subset in range(1,1 << k):
        for j in range(k):
            if not (subset >> j) & 1:
                continue
            prev = subset ^ (1 << j)
            if not prev:
                continue
            candidate = dp[prev] + dist[:,j]
            best = int(np.argmin(candidate))
            dp[subset,j] = candidate[best]
            parent[subset,j] = best
    costs = dp[-1] + np.array([g.bit_count() for g in groups])
    j = int(np.argmin(costs)); cost = int(costs[j]); subset = (1 << k)-1; route=[]
    while subset:
        route.append(groups[j]); nxt=int(parent[subset,j]); subset ^= 1 << j; j=nxt
    return cost, route[::-1]
