"""Shared causal Q2-RF mechanisms for MVP04 Phase B."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from .mvp03_bridge import MVP03
from v3_mvp03_src.historical import MVP02
from v3_mvp03_src.io_utils import sha256_array, sha256_file, write_csv, write_json
from v3_mvp03_src.phase_c_quest import aggregate_scores, query64, quest_bounds
from v3_mvp02_historical_src.block_selection import (
    BLOCK_TOKENS, indices_from_blocks, make_result, select_scores,
)
from v3_mvp02_historical_src.runtime import condition_forward, p0
from build_model.window_bypass import reshape_for_broadcast

HERE = Path(__file__).resolve().parents[1]
RAW = HERE / "results" / "raw"
SUMMARY = HERE / "results" / "summary"
CORRECTNESS = HERE / "results" / "correctness"
MVP03_RAW = MVP03 / "results" / "raw"
E0_RAW = MVP02 / "results" / "closed_loop" / "raw" / "D0_E0.npz"
D3_RAW = MVP02 / "results" / "closed_loop" / "raw" / "D3_Protect_L0.npz"
D3_EVENTS = MVP02 / "results" / "closed_loop" / "selection_events_D3_Protect_L0.json"
CALIBRATION_FRAMES = tuple(range(1, 7))
ACTIVE_FRAMES = tuple(range(7, 18))
LAYERS = (1, 2, 3)
BUDGETS = (256, 128, 128, 128)
RANK = 64
BLOCK_BUDGET = 128
NQ = 4096
D_MODEL = 256
SCALE = math.sqrt(D_MODEL)


def selection_for(frame: int, layer: int, blocks: np.ndarray, non_conditioning: int, method: str):
    blocks = np.asarray(blocks, dtype=np.int64)
    return make_result(
        inference_frame_id=frame, layer_id=layer, method=method,
        block_budget=len(blocks), token_indices=indices_from_blocks(blocks),
        block_ids=blocks, block_scores=None, non_conditioning_tokens=non_conditioning,
    )


def full_selection(frame: int, layer: int, non_conditioning: int):
    return selection_for(frame, layer, np.arange(256, dtype=np.int64), non_conditioning, "B-Full-Reference")


def post_rope_qk(module, q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Project and rotate current Q plus original condition K, without Attention.

    This is the standalone operation verified bitwise against condition_forward.
    It does not read probabilities, O1, current/future Q2 selections, or V.
    """
    q_heads = module._separate_heads(module.q_proj(q), module.num_heads)
    k_heads = module._separate_heads(module.k_proj(k[:, :NQ, :]), module.num_heads)
    module.freqs_cis = module.compute_cis(end_x=64, end_y=64).to(q.device)

    def rotate(heads: torch.Tensor) -> torch.Tensor:
        complex_heads = torch.view_as_complex(heads.float().reshape(*heads.shape[:-1], -1, 2))
        freqs = reshape_for_broadcast(module.freqs_cis, complex_heads)
        return torch.view_as_real(complex_heads * freqs).flatten(3).type_as(heads)

    q_post = rotate(q_heads)[0, 0].float()
    k_post = rotate(k_heads)[0, 0].float()
    if q_post.shape != (NQ, D_MODEL) or k_post.shape != (NQ, D_MODEL):
        raise RuntimeError("Unexpected causal post-RoPE Q/K shape")
    return q_post, k_post


def joint_saliency(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    return torch.linalg.vector_norm(q, dim=0) * torch.linalg.vector_norm(k, dim=0)


def build_causal_basis(q_frames: list[np.ndarray], k_frames: list[np.ndarray], device="cuda") -> dict:
    """Build B2-r64 using only the supplied, already-audited calibration frames."""
    if len(q_frames) != len(CALIBRATION_FRAMES) or len(k_frames) != len(CALIBRATION_FRAMES):
        raise ValueError("Causal basis requires exactly F1-F6 Q/K")
    q_cal = torch.cat([torch.from_numpy(q).to(device) for q in q_frames], dim=0)
    k_cal = torch.cat([torch.from_numpy(k).to(device) for k in k_frames], dim=0)
    _, singular, vh = torch.linalg.svd(q_cal.double(), full_matrices=False)
    full_basis = vh.T.float()
    saliency_original = joint_saliency(q_cal, k_cal)
    saliency_transformed = joint_saliency(q_cal @ full_basis, k_cal @ full_basis)
    coordinates = torch.topk(saliency_transformed, RANK).indices.sort().values
    basis = full_basis[:, coordinates].contiguous()
    return {
        "full_basis": full_basis, "singular_values": singular.float(),
        "saliency_original": saliency_original, "saliency_transformed": saliency_transformed,
        "coordinates": coordinates, "basis": basis,
    }


def build_q2_metadata(k_post: torch.Tensor, basis: torch.Tensor) -> dict:
    """Construct only metadata consumed by Q2; no full-score or residual probe."""
    k_low = k_post @ basis
    block_tokens = torch.from_numpy(BLOCK_TOKENS).to(k_post.device)
    low_blocks = k_low.index_select(0, block_tokens.reshape(-1)).reshape(256, 16, RANK)
    return {
        "basis": basis,
        "low_min": low_blocks.amin(dim=1).contiguous(),
        "low_max": low_blocks.amax(dim=1).contiguous(),
    }


def q2_scores(q_post: torch.Tensor, metadata: dict) -> torch.Tensor:
    representatives = query64(q_post)
    low = representatives @ metadata["basis"]
    return aggregate_scores(quest_bounds(low, metadata["low_min"], metadata["low_max"]))


def q2_select(q_post: torch.Tensor, metadata: dict) -> tuple[np.ndarray, np.ndarray]:
    scores = q2_scores(q_post, metadata)
    blocks = select_scores(scores.detach().cpu().numpy(), BLOCK_BUDGET)
    return blocks, scores.detach().float().cpu().numpy()


def relative_l2(candidate, reference) -> float:
    a = np.asarray(candidate, dtype=np.float32).ravel()
    b = np.asarray(reference, dtype=np.float32).ravel()
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-12))


def jaccard(a: np.ndarray, b: np.ndarray) -> float:
    union = int((a | b).sum())
    return 1.0 if union == 0 else float((a & b).sum() / union)
