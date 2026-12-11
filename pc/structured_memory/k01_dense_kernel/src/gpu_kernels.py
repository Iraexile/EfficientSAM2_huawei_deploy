"""Minimal Dense Self kernels inherited from CAT-02A-R Online Softmax structure."""
import torch
import triton
import triton.language as tl


@triton.jit
def query_kernel(Q, K, V, Out, NQ: tl.constexpr, NK: tl.constexpr,
                 BQ: tl.constexpr, BK: tl.constexpr):
    qi = tl.program_id(0) * BQ + tl.arange(0, BQ)
    d = tl.arange(0, 256)
    q = tl.load(Q + qi[:, None] * 256 + d[None, :])
    m = tl.full((BQ,), float("-inf"), tl.float32)
    l = tl.zeros((BQ,), tl.float32)
    acc = tl.zeros((BQ, 256), tl.float32)
    for off in range(0, tl.cdiv(NK, BK)):
        j = off * BK + tl.arange(0, BK)
        k = tl.load(K + j[None, :] * 256 + d[:, None])
        s = tl.dot(q, k, input_precision="ieee") * (1.0 / 16)
        nm = tl.maximum(m, tl.max(s, 1))
        alpha = tl.exp(m - nm)
        p = tl.exp(s - nm[:, None])
        v = tl.load(V + j[:, None] * 256 + d[None, :])
        acc = acc * alpha[:, None] + tl.dot(p, v, input_precision="ieee")
        l = l * alpha + tl.sum(p, 1)
        m = nm
    tl.store(Out + qi[:, None] * 256 + d[None, :], acc / l[:, None])


@triton.jit
def kv_partial_kernel(Q, K, V, Part, M, L, NQ: tl.constexpr, NK: tl.constexpr,
                      BQ: tl.constexpr, BK: tl.constexpr):
    qi = tl.program_id(0) * BQ + tl.arange(0, BQ)
    part = tl.program_id(1)
    d = tl.arange(0, 256)
    j = part * BK + tl.arange(0, BK)
    q = tl.load(Q + qi[:, None] * 256 + d[None, :])
    k = tl.load(K + j[None, :] * 256 + d[:, None])
    s = tl.dot(q, k, input_precision="ieee") * (1.0 / 16)
    m = tl.max(s, 1)
    p = tl.exp(s - m[:, None])
    v = tl.load(V + j[:, None] * 256 + d[None, :])
    z = tl.dot(p, v, input_precision="ieee")
    tl.store(Part + (part * NQ + qi[:, None]) * 256 + d[None, :], z)
    tl.store(M + part * NQ + qi, m)
    tl.store(L + part * NQ + qi, tl.sum(p, 1))


@triton.jit
def merge_kernel(Part, M, L, Out, NQ: tl.constexpr, NP: tl.constexpr, P2: tl.constexpr):
    qi = tl.program_id(0)
    p = tl.arange(0, P2)
    d = tl.arange(0, 256)
    mask = p < NP
    mval = tl.load(M + p * NQ + qi, mask=mask, other=float("-inf"))
    lval = tl.load(L + p * NQ + qi, mask=mask, other=0.0)
    m = tl.max(mval, 0)
    w = tl.exp(mval - m)
    z = tl.load(Part + (p[:, None] * NQ + qi) * 256 + d[None, :], mask=mask[:, None], other=0.0)
    out = tl.sum(z * w[:, None], 0) / tl.sum(lval * w, 0)
    tl.store(Out + qi * 256 + d, out)


def query_major(q, k, v, bq, bk):
    out = torch.empty_like(q)
    # K-01 minimum: disable software pipelining; default stages exceeded 99 KiB SMEM.
    query_kernel[(q.shape[-2] // bq,)](q, k, v, out, NQ=q.shape[-2], NK=k.shape[-2], BQ=bq, BK=bk, num_stages=1, num_warps=8)
    return out


def kv_major(q, k, v, bq, bk):
    nq, nk = q.shape[-2], k.shape[-2]
    parts = nk // bk
    partial = torch.empty((parts, nq, 256), dtype=q.dtype, device=q.device)
    m = torch.empty((parts, nq), dtype=q.dtype, device=q.device)
    l = torch.empty((parts, nq), dtype=q.dtype, device=q.device)
    out = torch.empty_like(q)
    kv_partial_kernel[(nq // bq, parts)](q, k, v, partial, m, l, NQ=nq, NK=nk, BQ=bq, BK=bk, num_stages=1, num_warps=8)
    merge_kernel[(nq,)](partial, m, l, out, NQ=nq, NP=parts, P2=triton.next_power_of_2(parts), num_stages=1, num_warps=8)
    return out
