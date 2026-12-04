"""Phase B calibration-isolated SVD skewing and joint Q/K saliency diagnosis."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

from .d3_replay import CORRECTNESS, HISTORICAL_EVENTS, RAW, SUMMARY
from .io_utils import write_csv, write_json
from .phase_a_timing import load_case, prepare_module
from v3_mvp02_historical_src.block_selection import (  # noqa: E402
    BLOCK_TOKENS, indices_from_blocks, make_result,
)
from v3_mvp02_historical_src.runtime import condition_forward, p0  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
POST_ROPE = RAW / "post_rope"
BASIS = RAW / "phase_b_basis"
CALIBRATION_FRAMES = (7, 8, 9)
EVALUATION_FRAMES = (12, 13, 14, 15, 16, 17)
LAYERS = (1, 2, 3)
RANKS = (32, 64)
NQ = 4096
D_MODEL = 256
SCALE = math.sqrt(D_MODEL)
TOKEN_K = 128
BLOCK_K = 8


def full_selection(case, event):
    non_conditioning = int(case["mask"].sum()) + NQ + case["num_excl"]
    blocks = np.arange(256, dtype=np.int64)
    return make_result(
        inference_frame_id=case["frame"], layer_id=case["layer"], method="B-Full-Probe",
        block_budget=256, token_indices=indices_from_blocks(blocks), block_ids=blocks,
        block_scores=None, non_conditioning_tokens=non_conditioning,
    )


def capture_post_rope(predictor, events) -> list[dict]:
    manifest = []
    with torch.inference_mode():
        for frame in sorted(set(CALIBRATION_FRAMES + EVALUATION_FRAMES)):
            for layer in LAYERS:
                path = POST_ROPE / f"f{frame:03d}_l{layer}.npz"
                if not path.exists():
                    case = load_case(frame, layer)
                    module = predictor.memory_attention.layers[layer].cross_attn_image
                    prepare_module(module, case)
                    _, _, details = condition_forward(
                        module, case["q"], case["k"], case["v"], case["num_excl"], layer,
                        full_selection(case, events[(frame, layer)]), capture_details=True,
                    )
                    q = details["q_post_rope"]
                    k = details["k_post_rope"]
                    if q.shape[0] != 1 or q.shape[1] != 1:
                        raise RuntimeError("Phase B expects one attention head")
                    q_np = q[0, 0].detach().float().cpu().numpy().copy()
                    k_np = k[0, 0, :NQ].detach().float().cpu().numpy().copy()
                    if q_np.shape != (NQ, D_MODEL) or k_np.shape != (NQ, D_MODEL):
                        raise RuntimeError("Unexpected post-RoPE shape")
                    np.savez(path, q=q_np, k_condition=k_np)
                    del case, details, q, k
                with np.load(path, allow_pickle=False) as source:
                    manifest.append({
                        "frame": frame, "layer": layer, "path": str(path.relative_to(HERE)),
                        "q_shape": list(source["q"].shape), "k_condition_shape": list(source["k_condition"].shape),
                        "role": "calibration" if frame in CALIBRATION_FRAMES else "evaluation",
                    })
                print(f"POST-ROPE F{frame} L{layer} ready", flush=True)
    return manifest


def load_qk(frame: int, layer: int, device="cuda") -> tuple[torch.Tensor, torch.Tensor]:
    with np.load(POST_ROPE / f"f{frame:03d}_l{layer}.npz", allow_pickle=False) as source:
        q = torch.from_numpy(source["q"]).to(device=device, dtype=torch.float32)
        k = torch.from_numpy(source["k_condition"]).to(device=device, dtype=torch.float32)
    return q, k


def joint_saliency(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    # Project-specific candidate definition, not the original InfiniGen formula.
    return torch.linalg.vector_norm(q, dim=0) * torch.linalg.vector_norm(k, dim=0)


def build_bases() -> tuple[dict, list[dict], list[dict]]:
    bases, diagnostics, saliency_rows = {}, [], []
    for layer in LAYERS:
        pairs = [load_qk(frame, layer) for frame in CALIBRATION_FRAMES]
        q_cal = torch.cat([item[0] for item in pairs], dim=0)
        k_cal = torch.cat([item[1] for item in pairs], dim=0)
        _, singular, vh = torch.linalg.svd(q_cal.double(), full_matrices=False)
        r = vh.T.float()
        if r.shape != (D_MODEL, D_MODEL):
            raise RuntimeError("Complete SVD basis shape mismatch")
        saliency_original = joint_saliency(q_cal, k_cal)
        saliency_transformed = joint_saliency(q_cal @ r, k_cal @ r)
        energy = singular.square()
        bases[layer] = {
            "r": r, "singular": singular.float(),
            "saliency_original": saliency_original,
            "saliency_transformed": saliency_transformed,
        }
        orthogonality = r.T @ r
        diagnostics.append({
            "layer": layer, "calibration_frames": list(CALIBRATION_FRAMES),
            "calibration_query_count": q_cal.shape[0], "basis_shape": list(r.shape),
            "orthogonality_max_absolute_error": float((orthogonality - torch.eye(D_MODEL, device="cuda")).abs().max()),
            "orthogonality_allclose_1e-5": bool(torch.allclose(orthogonality, torch.eye(D_MODEL, device="cuda"), atol=1e-5, rtol=1e-5)),
            "saliency_formula": "sqrt(sum_q Q_ij^2) * sqrt(sum_k K_ij^2); calibration only",
            "infigen_original_formula_claimed": False,
        })
        for coordinate in range(D_MODEL):
            saliency_rows.append({
                "layer": layer, "coordinate": coordinate,
                "original_joint_saliency": float(saliency_original[coordinate]),
                "transformed_joint_saliency": float(saliency_transformed[coordinate]),
                "singular_value": float(singular[coordinate]),
                "calibration_frames": "7,8,9",
            })
        np.savez(
            BASIS / f"l{layer}.npz", r=r.detach().cpu().numpy(),
            singular_values=singular.detach().float().cpu().numpy(),
            saliency_original=saliency_original.detach().cpu().numpy(),
            saliency_transformed=saliency_transformed.detach().cpu().numpy(),
            calibration_frames=np.asarray(CALIBRATION_FRAMES, dtype=np.int64),
        )
        del pairs, q_cal, k_cal, singular, vh
        torch.cuda.empty_cache()
    return bases, diagnostics, saliency_rows


def ranks_last_dim(values: torch.Tensor) -> torch.Tensor:
    order = torch.argsort(values, dim=-1)
    ranks = torch.empty_like(order)
    source = torch.arange(values.shape[-1], device=values.device).expand_as(values)
    ranks.scatter_(-1, order, source)
    return ranks


def rowwise_correlation(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    left = left.to(dtype=torch.float32)
    right = right.to(dtype=torch.float32)
    left = left - left.mean(dim=-1, keepdim=True)
    right = right - right.mean(dim=-1, keepdim=True)
    return (left * right).sum(dim=-1) / (
        torch.linalg.vector_norm(left, dim=-1) * torch.linalg.vector_norm(right, dim=-1) + 1e-12
    )


def recall_at_k(reference: torch.Tensor, candidate: torch.Tensor, k: int) -> torch.Tensor:
    ref = torch.topk(reference, k=k, dim=-1).indices
    pred = torch.topk(candidate, k=k, dim=-1).indices
    return (ref.unsqueeze(-1) == pred.unsqueeze(-2)).any(dim=-1).float().mean(dim=-1)


def global_spearman(reference: np.ndarray, candidate: np.ndarray) -> float:
    ref_rank = np.argsort(np.argsort(reference)).astype(np.float64)
    pred_rank = np.argsort(np.argsort(candidate)).astype(np.float64)
    return float(np.corrcoef(ref_rank, pred_rank)[0, 1])


def score_metrics(full: torch.Tensor, approx: torch.Tensor, block_tokens: torch.Tensor) -> dict:
    delta = approx - full
    per_query_l2 = torch.linalg.vector_norm(delta, dim=1) / (torch.linalg.vector_norm(full, dim=1) + 1e-12)
    per_query_rmse = delta.square().mean(dim=1).sqrt()
    worst = int(torch.argmax(per_query_l2).item())
    token_recall = recall_at_k(full, approx, TOKEN_K)
    full_block = full.index_select(1, block_tokens.reshape(-1)).reshape(NQ, 256, 16).amax(dim=-1)
    approx_block = approx.index_select(1, block_tokens.reshape(-1)).reshape(NQ, 256, 16).amax(dim=-1)
    block_recall = recall_at_k(full_block, approx_block, BLOCK_K)
    spearman_parts = []
    for start in range(0, NQ, 256):
        end = min(start + 256, NQ)
        spearman_parts.append(rowwise_correlation(
            ranks_last_dim(full[start:end]), ranks_last_dim(approx[start:end])
        ))
    spearman = torch.cat(spearman_parts)
    full_prob = torch.softmax(full, dim=-1)
    approx_prob = torch.softmax(approx, dim=-1)
    full_mass = full_prob.index_select(1, block_tokens.reshape(-1)).reshape(NQ, 256, 16).sum(dim=-1).mean(dim=0)
    approx_mass = approx_prob.index_select(1, block_tokens.reshape(-1)).reshape(NQ, 256, 16).sum(dim=-1).mean(dim=0)
    full_mass_np = full_mass.detach().cpu().numpy()
    approx_mass_np = approx_mass.detach().cpu().numpy()
    full_top128 = set(torch.topk(full_mass, 128).indices.cpu().tolist())
    approx_top128 = set(torch.topk(approx_mass, 128).indices.cpu().tolist())
    full_rank = np.argsort(np.argsort(-full_mass_np))
    approx_rank = np.argsort(np.argsort(-approx_mass_np))
    full_max = full.max(dim=1).values
    approx_max = approx.max(dim=1).values
    full_min = full.min(dim=1).values
    approx_min = approx.min(dim=1).values
    return {
        "score_rmse": float(delta.square().mean().sqrt()),
        "score_mae": float(delta.abs().mean()),
        "score_relative_l2": float(torch.linalg.vector_norm(delta) / (torch.linalg.vector_norm(full) + 1e-12)),
        "query_spearman_mean": float(spearman.mean()), "query_spearman_min": float(spearman.min()),
        "query_top128_token_recall_mean": float(token_recall.mean()),
        "query_top128_token_recall_min": float(token_recall.min()),
        "query_top8_block_recall_mean": float(block_recall.mean()),
        "query_top8_block_recall_min": float(block_recall.min()),
        "global_condition_mass_top128_block_recall": len(full_top128 & approx_top128) / 128,
        "global_condition_mass_spearman": global_spearman(full_mass_np, approx_mass_np),
        "global_block_mean_absolute_rank_error": float(np.abs(full_rank - approx_rank).mean()),
        "global_block_max_absolute_rank_error": int(np.abs(full_rank - approx_rank).max()),
        "query_relative_l2_p50": float(torch.quantile(per_query_l2, 0.5)),
        "query_relative_l2_p90": float(torch.quantile(per_query_l2, 0.9)),
        "query_relative_l2_p99": float(torch.quantile(per_query_l2, 0.99)),
        "query_relative_l2_max": float(per_query_l2.max()),
        "worst_query_index": worst, "worst_query_y": worst // 64, "worst_query_x": worst % 64,
        "worst_query_rmse": float(per_query_rmse[worst]),
        "query_max_score_signed_bias_mean": float((approx_max - full_max).mean()),
        "query_max_score_absolute_error_mean": float((approx_max - full_max).abs().mean()),
        "query_max_score_absolute_error_max": float((approx_max - full_max).abs().max()),
        "query_min_score_signed_bias_mean": float((approx_min - full_min).mean()),
        "condition_internal_softmax_diagnostic_only": True,
    }


def evaluate_case(frame: int, layer: int, basis: dict, block_tokens: torch.Tensor) -> tuple[list[dict], dict]:
    q, k = load_qk(frame, layer)
    full = (q @ k.T) / SCALE
    r = basis["r"]
    q_transformed = q @ r
    k_transformed = k @ r
    transformed_full = (q_transformed @ k_transformed.T) / SCALE
    transform_delta = transformed_full - full
    transform = {
        "frame": frame, "layer": layer, "role": "evaluation",
        "max_absolute_error": float(transform_delta.abs().max()),
        "relative_l2": float(torch.linalg.vector_norm(transform_delta) / (torch.linalg.vector_norm(full) + 1e-12)),
        "allclose_atol_1e-4_rtol_1e-4": bool(torch.allclose(full, transformed_full, atol=1e-4, rtol=1e-4)),
        "finite": bool(torch.isfinite(transformed_full).all()),
    }
    rows = []
    for method in ("B0", "B1", "B2"):
        for rank in RANKS:
            if method == "B0":
                indices = torch.topk(basis["saliency_original"], rank).indices.sort().values
                q_low, k_low = q[:, indices], k[:, indices]
                energy_retention = None  # Original coordinates are not the leading SVD subspace.
                saliency_concentration = float(torch.topk(basis["saliency_original"], rank).values.sum() / basis["saliency_original"].sum())
            elif method == "B1":
                indices = torch.arange(rank, device="cuda")
                q_low, k_low = q_transformed[:, :rank], k_transformed[:, :rank]
                energy_retention = float(basis["singular"].square()[:rank].sum() / basis["singular"].square().sum())
                saliency_concentration = float(basis["saliency_transformed"][:rank].sum() / basis["saliency_transformed"].sum())
            else:
                indices = torch.topk(basis["saliency_transformed"], rank).indices.sort().values
                q_low, k_low = q_transformed[:, indices], k_transformed[:, indices]
                energy_retention = float(basis["singular"].square()[indices].sum() / basis["singular"].square().sum())
                saliency_concentration = float(torch.topk(basis["saliency_transformed"], rank).values.sum() / basis["saliency_transformed"].sum())
            approx = (q_low @ k_low.T) / SCALE
            row = {
                "frame": frame, "layer": layer, "role": "evaluation", "method": method, "rank": rank,
                "calibration_frames": "7,8,9", "attention_scale_denominator": SCALE,
                "svd_energy_retention": energy_retention,
                "joint_saliency_concentration": saliency_concentration,
                "transform_flops": 0 if method == "B0" else int(4 * NQ * D_MODEL * rank),
                "low_rank_score_flops": int(2 * NQ * NQ * rank),
                "full_score_flops": int(2 * NQ * NQ * D_MODEL),
                "low_rank_qk_feature_read_bytes": int(2 * NQ * rank * 4),
                "full_qk_feature_read_bytes": int(2 * NQ * D_MODEL * 4),
                **score_metrics(full, approx, block_tokens),
            }
            rows.append(row)
            del q_low, k_low, approx
    del q, k, full, q_transformed, k_transformed, transformed_full
    torch.cuda.empty_cache()
    return rows, transform


def main() -> None:
    POST_ROPE.mkdir(parents=True, exist_ok=True)
    BASIS.mkdir(parents=True, exist_ok=True)
    events = {
        (item["frame"], item["layer"]): item
        for item in json.loads(HISTORICAL_EVENTS.read_text(encoding="utf-8"))
    }
    predictor = p0.build_predictor("topk")
    predictor.eval()
    capture = capture_post_rope(predictor, events)
    del predictor
    torch.cuda.empty_cache()
    write_json(SUMMARY / "phase_b_post_rope_manifest.json", {
        "cases": capture, "calibration_frames": list(CALIBRATION_FRAMES),
        "evaluation_frames": list(EVALUATION_FRAMES), "raw_not_git_delivered": True,
        "same_video_exploratory_validation_only": True,
    })
    bases, basis_diagnostics, saliency_rows = build_bases()
    block_tokens = torch.from_numpy(BLOCK_TOKENS).cuda()
    rows, transforms = [], []
    for frame in EVALUATION_FRAMES:
        for layer in LAYERS:
            case_rows, transform = evaluate_case(frame, layer, bases[layer], block_tokens)
            rows.extend(case_rows)
            transforms.append(transform)
            print(f"SCORE F{frame} L{layer}: B0/B1/B2 r=32/64 complete", flush=True)
    for layer in LAYERS:
        q, k = load_qk(7, layer)
        r = bases[layer]["r"]
        full = (q @ k.T) / SCALE
        transformed = ((q @ r) @ (k @ r).T) / SCALE
        delta = transformed - full
        transforms.append({
            "frame": 7, "layer": layer, "role": "calibration_spot_check",
            "max_absolute_error": float(delta.abs().max()),
            "relative_l2": float(torch.linalg.vector_norm(delta) / (torch.linalg.vector_norm(full) + 1e-12)),
            "allclose_atol_1e-4_rtol_1e-4": bool(torch.allclose(full, transformed, atol=1e-4, rtol=1e-4)),
            "finite": bool(torch.isfinite(transformed).all()),
        })
        del q, k, r, full, transformed, delta
    write_csv(SUMMARY / "phase_b_score_metrics.csv", rows)
    write_csv(SUMMARY / "phase_b_transform_checks.csv", transforms)
    write_csv(SUMMARY / "phase_b_basis_diagnostics.csv", basis_diagnostics)
    write_csv(SUMMARY / "phase_b_joint_saliency.csv", saliency_rows)
    validation = {
        "phase": "B", "evaluation_case_count": len({(row["frame"], row["layer"]) for row in rows}),
        "expected_evaluation_case_count": 18, "metric_row_count": len(rows), "expected_metric_row_count": 108,
        "methods": ["B0", "B1", "B2"], "ranks": list(RANKS),
        "calibration_frames": list(CALIBRATION_FRAMES), "evaluation_frames": list(EVALUATION_FRAMES),
        "evaluation_frames_never_used_for_basis_or_ranking": True,
        "same_video_exploratory_validation_not_cross_video_generalization": True,
        "all_transforms_finite": all(row["finite"] for row in transforms),
        "all_transforms_allclose_1e-4": all(row["allclose_atol_1e-4_rtol_1e-4"] for row in transforms),
        "all_metrics_finite": all(math.isfinite(value) for row in rows for value in row.values() if isinstance(value, float)),
        "condition_internal_softmax_not_global_o1": True,
        "status": "PASS" if len(rows) == 108 and len(transforms) == 21 and all(row["finite"] for row in transforms) else "FAIL",
    }
    write_json(CORRECTNESS / "phase_b_validation.json", validation)
    print(json.dumps(validation, indent=2), flush=True)
    if validation["status"] != "PASS":
        raise SystemExit("Phase B validation failed")


if __name__ == "__main__":
    main()
