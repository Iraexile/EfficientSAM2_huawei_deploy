"""Frozen B3a attention replay and oracle score computation."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from .assets import DYNAMIC_ROOT, case_name
from .block_selection import BLOCK_TOKENS, NUM_BLOCKS, NUM_TOKENS

EPS = 1e-12


def load_frozen_case(policy: str, frame: int, layer: int, device="cuda") -> dict:
    case = DYNAMIC_ROOT / case_name(policy, frame, layer)
    q, k, v = [
        torch.from_numpy(np.load(case / f"trace_input_{i}.npy")).to(device)
        for i in range(3)
    ]
    reference = torch.from_numpy(
        np.fromfile(case / "ref_0.bin", dtype=np.float32).reshape(1, 4096, 256).copy()
    ).to(device)
    return {"q": q, "k": k, "v": v, "reference": reference, "case_dir": case}


def explicit_attention(module, q, k, v, return_probs=False):
    scores = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(q.size(-1)))
    probs = torch.softmax(scores, dim=-1)
    attn = torch.matmul(probs, v)
    out = module.out_proj(module._recombine_heads(attn))
    if return_probs:
        return out, attn, probs
    return out, attn


def gather_condition(k, v, token_indices):
    index = torch.as_tensor(token_indices, device=k.device, dtype=torch.long)
    k_cond = k[:, :, :4096, :].index_select(2, index)
    v_cond = v[:, :, :4096, :].index_select(2, index)
    return (
        torch.cat((k_cond, k[:, :, 4096:, :]), dim=2),
        torch.cat((v_cond, v[:, :, 4096:, :]), dim=2),
    )


def replay_selection(module, case: dict, token_indices, return_probs=False):
    indices = torch.as_tensor(token_indices, dtype=torch.long, device=case["q"].device)
    k, v = gather_condition(case["k"], case["v"], indices)
    return explicit_attention(module, case["q"], k, v, return_probs=return_probs)


def oracle_scores(probs: torch.Tensor, v: torch.Tensor, query_chunk: int = 32) -> dict:
    """Compute O1 and the exact single-block ablation identity in query chunks."""
    if probs.shape[0] != 1 or probs.shape[1] != 1 or probs.shape[2] != NUM_TOKENS:
        raise ValueError(f"Unexpected attention shape: {tuple(probs.shape)}")
    nq = probs.shape[2]
    token_mass_sum = torch.zeros(NUM_TOKENS, dtype=torch.float64, device=probs.device)
    ablation_square_sum = torch.zeros(NUM_BLOCKS, dtype=torch.float64, device=probs.device)
    cond_mass_parts = []
    min_denominator = float("inf")
    permutation = torch.from_numpy(BLOCK_TOKENS.reshape(-1)).to(probs.device)
    v_blocks = v[0, 0, :NUM_TOKENS].index_select(0, permutation).reshape(NUM_BLOCKS, 16, v.shape[-1])
    for start in range(0, nq, query_chunk):
        end = min(start + query_chunk, nq)
        p = probs[0, 0, start:end]
        p_cond = p[:, :NUM_TOKENS]
        token_mass_sum += p_cond.sum(dim=0).double()
        cond_mass_parts.append(p_cond.sum(dim=1))
        p_blocks = p_cond.index_select(1, permutation).reshape(end - start, NUM_BLOCKS, 16)
        mass = p_blocks.sum(dim=-1)
        contribution = torch.einsum("qbt,btd->qbd", p_blocks, v_blocks)
        output = torch.einsum("qk,kd->qd", p, v[0, 0])
        denominator = 1.0 - mass
        min_denominator = min(min_denominator, float(denominator.min()))
        if min_denominator <= 1e-6:
            raise RuntimeError("Ablation denominator requires direct recomputation fallback")
        delta = (contribution - mass.unsqueeze(-1) * output.unsqueeze(1)) / denominator.unsqueeze(-1)
        ablation_square_sum += delta.square().sum(dim=(0, 2)).double()
    token_mass = token_mass_sum / nq
    block_tokens = torch.from_numpy(BLOCK_TOKENS).to(probs.device)
    o1 = token_mass[block_tokens].sum(dim=1)
    o2 = torch.sqrt(ablation_square_sum / nq)
    return {
        "token_mass": token_mass.float(),
        "o1": o1.float(),
        "o2": o2.float(),
        "query_cond_mass": torch.cat(cond_mass_parts),
        "min_ablation_denominator": min_denominator,
    }


def validate_ablation_identity(module, case: dict, baseline_attn, block_ids, block_scores) -> list:
    """Directly remove sampled blocks and compare their measured RMS to O2."""
    records = []
    nq = case["q"].shape[2]
    for block_id in block_ids:
        removed = torch.from_numpy(BLOCK_TOKENS[int(block_id)]).to(case["q"].device)
        keep_np = np.setdiff1d(np.arange(NUM_TOKENS), removed.cpu().numpy(), assume_unique=True)
        direct_attn = replay_selection(module, case, keep_np)[1]
        direct_rms = torch.sqrt((baseline_attn - direct_attn).square().sum() / nq).item()
        predicted = float(block_scores[int(block_id)])
        records.append({
            "block_id": int(block_id),
            "predicted_rms": predicted,
            "direct_rms": direct_rms,
            "absolute_difference": abs(predicted - direct_rms),
            "relative_difference": abs(predicted - direct_rms) / (abs(direct_rms) + EPS),
        })
    return records


def error_metrics(candidate: torch.Tensor, reference: torch.Tensor) -> dict:
    delta = candidate - reference
    delta_np = delta.detach().float().cpu().numpy().reshape(4096, 256)
    ref_np = reference.detach().float().cpu().numpy().reshape(4096, 256)
    abs_delta = np.abs(delta_np)
    query_l2 = np.sqrt((delta_np ** 2).sum(axis=1))
    query_relative = query_l2 / (np.sqrt((ref_np ** 2).sum(axis=1)) + EPS)
    worst = int(np.argmax(query_l2))
    tolerance = 1e-4 + 1e-4 * np.abs(ref_np)
    return {
        "max_absolute_error": float(abs_delta.max()),
        "mean_absolute_error": float(abs_delta.mean()),
        "rmse": float(np.sqrt(np.mean(delta_np ** 2))),
        "relative_l2": float(np.linalg.norm(delta_np) / (np.linalg.norm(ref_np) + EPS)),
        "cosine_similarity": float(np.dot(candidate.detach().float().cpu().numpy().reshape(-1), ref_np.reshape(-1)) / (
            np.linalg.norm(candidate.detach().float().cpu().numpy()) * np.linalg.norm(ref_np) + EPS
        )),
        "query_relative_l2_p50": float(np.quantile(query_relative, 0.5, method="linear")),
        "query_relative_l2_p90": float(np.quantile(query_relative, 0.9, method="linear")),
        "query_relative_l2_p99": float(np.quantile(query_relative, 0.99, method="linear")),
        "query_relative_l2_max": float(query_relative.max()),
        "nan_count": int(np.isnan(candidate.detach().cpu().numpy()).sum()),
        "inf_count": int(np.isinf(candidate.detach().cpu().numpy()).sum()),
        "strict_tolerance_violations": int((abs_delta > tolerance).sum()),
        "worst_query_id": worst,
        "worst_query_y": worst // 64,
        "worst_query_x": worst % 64,
    }


def mass_metrics(scores: dict, probs: torch.Tensor, token_indices: np.ndarray) -> dict:
    token_mass = scores["token_mass"]
    indices = torch.as_tensor(token_indices, dtype=torch.long, device=token_mass.device)
    cond_mass = scores["query_cond_mass"]
    cond_mean = float(cond_mass.mean())
    selected = float(token_mass[indices].sum())
    selected_per_query = probs[0, 0].index_select(1, indices).sum(dim=1)
    query_loss = (cond_mass - selected_per_query).detach().float().cpu().numpy()
    return {
        "condition_attention_mass": cond_mean,
        "selected_attention_mass": selected,
        "condition_mass_retention": selected / cond_mean if cond_mean > 0 else None,
        "excluded_global_attention_mass": cond_mean - selected,
        "query_loss_mass_p50": float(np.quantile(query_loss, 0.5, method="linear")),
        "query_loss_mass_p90": float(np.quantile(query_loss, 0.9, method="linear")),
        "query_loss_mass_p99": float(np.quantile(query_loss, 0.99, method="linear")),
        "query_loss_mass_max": float(query_loss.max()),
    }
