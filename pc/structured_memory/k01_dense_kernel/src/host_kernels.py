"""Executable Host-orchestrated Dense Attention mechanisms; not a native CPU kernel."""
import math
import torch

SCALE = 1.0 / 16.0


def dense(q, k, v):
    scores = (q @ k.transpose(-1, -2)) * SCALE
    return torch.softmax(scores, dim=-1) @ v


def _update(q, k, v, m, l, acc):
    scores = (q @ k.transpose(-1, -2)) * SCALE
    new_m = torch.maximum(m, scores.max(dim=-1).values)
    alpha = torch.exp(m - new_m)
    p = torch.exp(scores - new_m.unsqueeze(-1))
    acc = acc * alpha.unsqueeze(-1) + p @ v
    l = l * alpha + p.sum(dim=-1)
    return new_m, l, acc


def query_major(q, k, v, bq, bk):
    """Outer Query tile, inner KV tile; m/l/z remain live across the full KV loop."""
    out = torch.empty_like(q)
    for q0 in range(0, q.shape[-2], bq):
        qs = q[..., q0:q0 + bq, :]
        rows = qs.shape[-2]
        m = torch.full(qs.shape[:-1], -float("inf"), dtype=q.dtype, device=q.device)
        l = torch.zeros_like(m)
        acc = torch.zeros_like(qs)
        for k0 in range(0, k.shape[-2], bk):
            m, l, acc = _update(qs, k[..., k0:k0 + bk, :], v[..., k0:k0 + bk, :], m, l, acc)
        out[..., q0:q0 + rows, :] = acc / l.unsqueeze(-1)
    return out


def hierarchical(q, k, v, bq, bk, r):
    """Superblock of r Query tiles; KV outer, Query-tile inner within each superblock."""
    out = torch.empty_like(q)
    step = bq * r
    for base in range(0, q.shape[-2], step):
        count = min(step, q.shape[-2] - base)
        qs = q[..., base:base + count, :]
        m = torch.full(qs.shape[:-1], -float("inf"), dtype=q.dtype, device=q.device)
        l = torch.zeros_like(m)
        acc = torch.zeros_like(qs)
        for k0 in range(0, k.shape[-2], bk):
            ks = k[..., k0:k0 + bk, :]
            vs = v[..., k0:k0 + bk, :]
            for inner in range(0, count, bq):
                sl = slice(inner, min(inner + bq, count))
                m0, l0, a0 = _update(qs[..., sl, :], ks, vs, m[..., sl], l[..., sl], acc[..., sl, :])
                m[..., sl] = m0; l[..., sl] = l0; acc[..., sl, :] = a0
        out[..., base:base + count, :] = acc / l.unsqueeze(-1)
    return out


def kv_major(q, k, v, bq, bk):
    """Outer KV tile produces independent m/l/z partials; a separate global merge follows."""
    nq = q.shape[-2]
    nk = math.ceil(k.shape[-2] / bk)
    partial = q.new_empty((nk,) + q.shape)
    ms = q.new_empty((nk,) + q.shape[:-1])
    ls = q.new_empty((nk,) + q.shape[:-1])
    for part, k0 in enumerate(range(0, k.shape[-2], bk)):
        ks = k[..., k0:k0 + bk, :]
        vs = v[..., k0:k0 + bk, :]
        for q0 in range(0, nq, bq):
            qs = q[..., q0:q0 + bq, :]
            scores = (qs @ ks.transpose(-1, -2)) * SCALE
            m = scores.max(dim=-1).values
            p = torch.exp(scores - m.unsqueeze(-1))
            partial[part, ..., q0:q0 + qs.shape[-2], :] = p @ vs
            ms[part, ..., q0:q0 + qs.shape[-2]] = m
            ls[part, ..., q0:q0 + qs.shape[-2]] = p.sum(dim=-1)
    m = ms.max(dim=0).values
    weight = torch.exp(ms - m.unsqueeze(0))
    return (partial * weight.unsqueeze(-1)).sum(dim=0) / (ls * weight).sum(dim=0).unsqueeze(-1)
