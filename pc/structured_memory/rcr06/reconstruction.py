"""RCR-06 frozen old-Q50 coordinates; only projected-update recovery changes."""
from dataclasses import dataclass
import torch

@dataclass
class Plan:
    keep: torch.Tensor
    missing: torch.Tensor
    neighbors: torch.Tensor
    weights: torch.Tensor
    inverse: torch.Tensor
    valid: torch.Tensor | None = None
    counts: torch.Tensor | None = None

_CACHE = {}

def fixed(device, mode):
    key = (str(device), mode)
    if key in _CACHE:
        return _CACHE[key]
    if mode == 'Q100':
        keep = torch.arange(4096, device=device)
        empty = keep[:0]
        plan = Plan(keep, empty, torch.empty((0, 0), dtype=torch.long, device=device),
                    torch.empty((0, 0), dtype=torch.float32, device=device), keep)
    else:
        assert mode in ('R0', 'R1', 'R2')
        # Exact RCR-01 cell-major A,D order, not globally sorted checkerboard order.
        cells = [[r*64+c, r*64+c+1, (r+1)*64+c, (r+1)*64+c+1]
                 for r in range(0, 64, 2) for c in range(0, 64, 2)]
        keep_list = [cell[i] for cell in cells for i in (0, 3)]
        missing_list = [i for i in range(4096) if (i//64+i%64) % 2]
        slot = {token: i for i, token in enumerate(keep_list)}
        inverse = [0]*4096
        for b, cell in enumerate(cells):
            for t, s in zip(cell, (0, 0, 0, 1)):
                inverse[t] = 2*b+s
        neighbors, weights = [], []
        width = 4 if mode == 'R2' else 2 if mode == 'R1' else 1
        for token in missing_list:
            r, c = divmod(token, 64)
            if mode == 'R2':
                adjacent = [(rr, cc) for rr, cc in ((r-1,c),(r+1,c),(r,c-1),(r,c+1))
                            if 0 <= rr < 64 and 0 <= cc < 64]
                group = [slot[rr*64+cc] for rr, cc in adjacent]
            else:
                block = (r//2)*32+c//2
                group = [2*block, 2*block+1] if mode == 'R1' else [2*block]
            n = len(group)
            neighbors.append(group+[group[0]]*(width-n))
            weights.append([1./n]*n+[0.]*(width-n))
        plan = Plan(torch.tensor(keep_list, device=device), torch.tensor(missing_list, device=device),
                    torch.tensor(neighbors, device=device),
                    torch.tensor(weights, dtype=torch.float32, device=device),
                    torch.tensor(inverse, device=device))
    plan.valid = (plan.weights > 0).to(torch.float32)
    plan.counts = plan.valid.sum(1)
    _CACHE[key] = plan
    return plan

def restore(projected, plan, mode):
    """Each retained row is copied exactly; compute averages for missing rows only."""
    assert projected.shape == (1, plan.keep.numel(), 256)
    output = projected.new_empty((1, 4096, 256))
    output.index_copy_(1, plan.keep, projected)
    if plan.missing.numel():
        if mode == 'R1':
            # One mean per original 2x2, reused by both absent positions.
            means = (projected[:, 0::2]+projected[:, 1::2])*.5
            missing_update = means.index_select(1, plan.neighbors[:, 0]//2)
        elif mode == 'R2':
            values = projected.index_select(1, plan.neighbors.flatten()).reshape(1, 2048, 4, 256)
            missing_update = (values*plan.valid[None, :, :, None].to(projected.dtype)).sum(2)/plan.counts[None, :, None].to(projected.dtype)
        else:
            assert mode == 'R0'
            missing_update = projected.index_select(1, plan.neighbors[:, 0])
        output.index_copy_(1, plan.missing, missing_update)
    return output

def contracts(plan):
    n = plan.keep.numel()
    assert n in (2048, 4096) and len(torch.unique(plan.keep)) == n
    if n == 2048:
        assert torch.equal(plan.keep.remainder(64).remainder(2), (plan.keep//64).remainder(2))
        assert plan.missing.numel() == 2048
        assert torch.allclose(plan.weights.sum(1), torch.ones(2048, device=plan.keep.device), atol=1e-7, rtol=0)
    return dict(query_rows=n, key_rows=4096, value_rows=4096,
                representative_order='RCR01 cell-major A,D' if n==2048 else 'identity',
                unique=True, full_output_rows=4096)
