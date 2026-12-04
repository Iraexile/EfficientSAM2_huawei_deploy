"""Phase D target-layer projection diagnostics with explicit availability boundaries."""
from __future__ import annotations

import json

import numpy as np
import torch
import torch.nn.functional as F

from .d3_replay import CORRECTNESS, RAW, SUMMARY
from .io_utils import write_csv, write_json
from .phase_a_timing import load_case
from .phase_b_skewing import load_qk
from .phase_c_quest import LAYERS, SCALE, query64
from .phase_d_access import FRAMES, q2_from_q64, load_metadata
from v3_mvp02_historical_src.block_selection import select_scores  # noqa: E402
from v3_mvp02_historical_src.runtime import p0  # noqa: E402
from sam2.modeling.position_encoding import apply_rotary_enc  # noqa: E402

VARIANTS = ("E0_raw_projection", "E1_norm2_projection", "E2_self_attention_control")


def project_and_rope(module, values: torch.Tensor) -> torch.Tensor:
    """Use the target layer's own q_proj and RoPE; no other layer's Query is reused."""
    projected = module.q_proj(values)
    heads = module._separate_heads(projected, module.num_heads)
    freqs = module.freqs_cis.to(device=heads.device)
    if freqs.shape[0] != heads.shape[-2]:
        freqs = module.compute_cis(end_x=64, end_y=64).to(device=heads.device)
    roped, _ = apply_rotary_enc(
        heads, heads, freqs_cis=freqs, repeat_freqs_k=False,
    )
    return roped[0, 0].detach().float()


def set_recall(candidate: np.ndarray, reference: np.ndarray) -> float:
    return len(set(candidate.tolist()) & set(reference.tolist())) / 128


def evaluate(predictor) -> list[dict]:
    rows = []
    with torch.inference_mode():
        for frame in FRAMES:
            for layer_id in LAYERS:
                case = load_case(frame, layer_id)
                with np.load(RAW / "candidate_states" / f"f{frame:03d}_l{layer_id}.npz", allow_pickle=False) as source:
                    layer_input = torch.from_numpy(source["layer_input"]).cuda()
                layer = predictor.memory_attention.layers[layer_id]
                cross = layer.cross_attn_image
                actual_pre = case["q"]
                actual_q, k = load_qk(frame, layer_id)
                after_sa = layer._forward_sa(layer_input, None)
                variant_inputs = {
                    "E0_raw_projection": layer_input,
                    "E1_norm2_projection": layer.norm2(layer_input),
                    "E2_self_attention_control": layer.norm2(after_sa),
                }
                control_pre = variant_inputs["E2_self_attention_control"]
                pre_delta = control_pre - actual_pre
                control_pre_bitwise = bool(torch.equal(control_pre, actual_pre))
                control_pre_relative = float(
                    torch.linalg.vector_norm(pre_delta) / (torch.linalg.vector_norm(actual_pre) + 1e-12)
                )
                actual_q64 = query64(actual_q)
                actual_score64 = (actual_q64 @ k.T) / SCALE
                with np.load(RAW / "phase_d_trace" / f"f{frame:03d}_l{layer_id}.npz", allow_pickle=False) as source:
                    actual_q2_blocks = source["q2_blocks"].copy()
                    o1_blocks = source["o1_blocks"].copy()
                metadata = load_metadata(layer_id)
                for variant, values in variant_inputs.items():
                    predicted_q = project_and_rope(cross, values)
                    delta = predicted_q - actual_q
                    cosine = F.cosine_similarity(predicted_q, actual_q, dim=-1)
                    predicted_q64 = query64(predicted_q)
                    predicted_score64 = (predicted_q64 @ k.T) / SCALE
                    score_delta = predicted_score64 - actual_score64
                    q2_scores = q2_from_q64(predicted_q64, metadata)
                    predicted_blocks = select_scores(q2_scores.cpu().numpy(), 128)
                    is_control = variant == "E2_self_attention_control"
                    rows.append({
                        "frame": frame, "layer": layer_id, "variant": variant,
                        "input_source": "current_frame_target_layer_input_after_exact_self_attention" if is_control else "current_frame_target_layer_input_before_self_attention",
                        "target_layer_q_projection_used": True, "layernorm2_applied": variant != "E0_raw_projection",
                        "self_attention_applied": is_control, "rope_applied": True,
                        "query_position_encoding_added": False,
                        "availability": "after_target_query_generation_zero_lead" if is_control else "after_previous_layer_output_before_target_self_attention",
                        "effective_lead": "zero" if is_control else "structural_opportunity_only_no_latency_measured",
                        "query_relative_l2": float(torch.linalg.vector_norm(delta) / (torch.linalg.vector_norm(actual_q) + 1e-12)),
                        "query_rmse": float(delta.square().mean().sqrt()),
                        "query_cosine_mean": float(cosine.mean()), "query_cosine_min": float(cosine.min()),
                        "q64_score_relative_l2": float(torch.linalg.vector_norm(score_delta) / (torch.linalg.vector_norm(actual_score64) + 1e-12)),
                        "q64_score_rmse": float(score_delta.square().mean().sqrt()),
                        "q2_recall_at_128": set_recall(predicted_blocks, actual_q2_blocks),
                        "o1_recall_at_128": set_recall(predicted_blocks, o1_blocks),
                        "control_preprojection_bitwise": control_pre_bitwise if is_control else None,
                        "control_preprojection_relative_l2": control_pre_relative if is_control else None,
                        "postrope_allclose_atol_rtol_1e_4": bool(torch.allclose(predicted_q, actual_q, atol=1e-4, rtol=1e-4)) if is_control else None,
                        "finite": bool(torch.isfinite(predicted_q).all() and torch.isfinite(predicted_score64).all()),
                        "real_prefetch_or_latency_measured": False,
                    })
                    del predicted_q, delta, cosine, predicted_q64, predicted_score64, score_delta, q2_scores
                print(f"LAYER PREDICTION F{frame} L{layer_id}: 3 variants complete", flush=True)
                del case, layer_input, actual_pre, actual_q, k, after_sa, variant_inputs, metadata
                torch.cuda.empty_cache()
    return rows


def main() -> None:
    predictor = p0.build_predictor("topk")
    predictor.eval()
    rows = evaluate(predictor)
    write_csv(SUMMARY / "phase_d_layer_prediction.csv", rows)
    controls = [row for row in rows if row["variant"] == "E2_self_attention_control"]
    validation = {
        "phase": "D-layer-prediction", "row_count": len(rows), "expected_row_count": 99,
        "case_count": len({(row["frame"], row["layer"]) for row in rows}),
        "variants": list(VARIANTS), "all_outputs_finite": all(row["finite"] for row in rows),
        "control_preprojection_all_bitwise": all(row["control_preprojection_bitwise"] for row in controls),
        "control_postrope_all_allclose_1e_4": all(row["postrope_allclose_atol_rtol_1e_4"] for row in controls),
        "control_has_zero_lead": all(row["effective_lead"] == "zero" for row in controls),
        "early_variants_skip_self_attention": all(
            not row["self_attention_applied"] for row in rows if row["variant"] != "E2_self_attention_control"
        ),
        "target_layer_projection_and_rope_used": all(
            row["target_layer_q_projection_used"] and row["rope_applied"] for row in rows
        ),
        "query_position_encoding_added": False,
        "real_prefetch_or_latency_measured": False, "phase_e_closed_loop_executed": False,
    }
    validation["status"] = "PASS" if all([
        validation["row_count"] == 99, validation["case_count"] == 33,
        validation["all_outputs_finite"], validation["control_preprojection_all_bitwise"],
        validation["control_postrope_all_allclose_1e_4"], validation["control_has_zero_lead"],
        validation["early_variants_skip_self_attention"], validation["target_layer_projection_and_rope_used"],
    ]) else "FAIL"
    write_json(CORRECTNESS / "phase_d_layer_validation.json", validation)
    print(json.dumps(validation, indent=2), flush=True)
    if validation["status"] != "PASS":
        raise SystemExit("Phase D layer-prediction validation failed")


if __name__ == "__main__":
    main()
