"""V3-MVP02 Phase A: source audit, weights, budgets, and full control."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
from src.assets import CASES, CHECKPOINT, DYNAMIC_ROOT, P0_ROOT, VIDEO, case_name, environment, sha256_array, sha256_file  # noqa: E402
from src.common import write_csv, write_json  # noqa: E402
from src.runtime import install_layer_budget_selector, p0, validate_budgets  # noqa: E402
from src.block_selection import BLOCK_TOKENS, indices_from_blocks, select_scores  # noqa: E402
from src.replay import explicit_attention, load_frozen_case, replay_selection  # noqa: E402

SUMMARY = HERE / "results" / "summary"
CORRECTNESS = HERE / "results" / "correctness"
VENDOR = ROOT / "pc" / "vendor" / "Efficient-SAM2"
SOURCE_SPECS = [
    ("pc/vendor/Efficient-SAM2/sam2/modeling/memory_attention.py", "18-120,124-185", "cloned layer structure; sequential state; shared memory"),
    ("pc/vendor/Efficient-SAM2/sam2/modeling/sam/transformer.py", "191-258,321-389", "Q/K/V/output projections and RoPE attention"),
    ("pc/vendor/Efficient-SAM2/build_model/window_bypass.py", "1191-1255,1305-1404,1661-1705,1710-1838", "actual SMR path, layer_idx, per-layer masks and RoPE"),
    ("pc/vendor/Efficient-SAM2/sam2/modeling/sam2_base.py", "795-1023,1075-1308", "memory concat, temporal/object positions, mask decoder, FIFO update"),
    ("pc/vendor/Efficient-SAM2/sam2/modeling/sam2_utils.py", "19-61,64-89", "conditioning-frame selection, temporal PE and deep clones"),
    ("pc/vendor/Efficient-SAM2/sam2/configs/sam2.1/sam2.1_hiera_t.yaml", "29-60,87-108", "four-layer Tiny configuration and common dimensions"),
    ("pc/structured_memory/v3_selector/src/runtime.py", "126-234", "MVP01 online Oracle and hard-coded 128-block issue"),
]


def architecture_audit(predictor) -> tuple[list[dict], dict]:
    rows = []
    for layer_id, layer in enumerate(predictor.memory_attention.layers):
        ca, sa = layer.cross_attn_image, layer.self_attn
        rows.append({
            "layer_id": layer_id, "layer_class": layer.__class__.__name__,
            "cross_attention_class": ca.__class__.__name__, "self_attention_class": sa.__class__.__name__,
            "d_model": layer.d_model, "dim_feedforward": layer.dim_feedforward,
            "num_heads": ca.num_heads, "head_dim": ca.internal_dim // ca.num_heads,
            "q_proj_shape": list(ca.q_proj.weight.shape), "k_proj_shape": list(ca.k_proj.weight.shape),
            "v_proj_shape": list(ca.v_proj.weight.shape), "out_proj_shape": list(ca.out_proj.weight.shape),
            "rope_k_repeat": ca.rope_k_repeat, "rope_theta": ca.compute_cis.keywords.get("theta"),
            "rope_feat_sizes": [64, 64], "pos_enc_at_attn": layer.pos_enc_at_attn,
            "pos_enc_at_cross_attn_keys": layer.pos_enc_at_cross_attn_keys,
            "pos_enc_at_cross_attn_queries": layer.pos_enc_at_cross_attn_queries,
            "activation": layer.activation_str,
        })
    named_parameters = dict(predictor.memory_attention.named_parameters())
    storage_independent = True
    hash_differences = []
    for suffix in [n.split(".", 2)[2] for n in named_parameters if n.startswith("layers.0.")]:
        params = [named_parameters[f"layers.{layer}.{suffix}"] for layer in range(4)]
        storage_independent &= len({p.data_ptr() for p in params}) == 4
        hashes = [hashlib.sha256(p.detach().cpu().numpy().tobytes()).hexdigest() for p in params]
        hash_differences.append({"parameter_suffix": suffix, "distinct_hash_count": len(set(hashes))})
    details = {
        "layer_count": len(predictor.memory_attention.layers),
        "same_config_template": True,
        "layer_specific_structural_branch": False,
        "layer_idx_role": "selects mem_masks[layer_idx] and propagates the sequential layer index; not a network-structure switch",
        "independent_parameter_storage": bool(storage_independent),
        "parameter_hash_checks": hash_differences,
        "query_state": "current visual feature + 0.1*curr_pos, then sequential self-attention, cross-attention residual and FFN; layer l+1 receives layer l output",
        "memory_sharing": "the same detached memory and memory_pos tensors are passed to every layer",
        "projection_rope": "each layer has independent trained projections and identical configured RoPE dimensions; spatial+temporal memory PE is shared, object pointers are tail tokens excluded from RoPE",
        "smr_fifo": "four recent-frame attention maps generate four masks; per-object stack retains five entries and each layer consumes its own mask",
        "decoder_and_feedback": "fourth-layer output is final-normed and reshaped into pix_feat for SAM mask decoder; predicted masks then enter memory encoder and later-frame FIFO/state",
        "functional_role_caution": "No source evidence assigns identity recognition to L0 or refinement to L1-L3.",
    }
    return rows, details


def weight_records(predictor) -> tuple[list[dict], list[dict]]:
    summaries, spectra = [], []
    for layer_id, layer in enumerate(predictor.memory_attention.layers):
        modules = {
            "cross.q_proj": layer.cross_attn_image.q_proj,
            "cross.k_proj": layer.cross_attn_image.k_proj,
            "cross.v_proj": layer.cross_attn_image.v_proj,
            "cross.out_proj": layer.cross_attn_image.out_proj,
            "self.q_proj": layer.self_attn.q_proj,
            "self.k_proj": layer.self_attn.k_proj,
            "self.v_proj": layer.self_attn.v_proj,
            "self.out_proj": layer.self_attn.out_proj,
            "ffn.linear1": layer.linear1, "ffn.linear2": layer.linear2,
            "norm1": layer.norm1, "norm2": layer.norm2, "norm3": layer.norm3,
        }
        for name, module in modules.items():
            weight = module.weight.detach().float()
            original_shape = list(weight.shape)
            matrix = weight.reshape(1, -1) if weight.ndim == 1 else weight
            singular = torch.linalg.svdvals(matrix).detach().cpu().numpy().astype(np.float64)
            energy = singular ** 2
            total_energy = float(energy.sum())
            probabilities = singular / singular.sum() if singular.sum() > 0 else singular
            nonzero = probabilities > 0
            effective_rank = float(np.exp(-(probabilities[nonzero] * np.log(probabilities[nonzero])).sum())) if nonzero.any() else 0.0
            cumulative = np.cumsum(energy) / (total_energy + 1e-30)
            row = {
                "layer_id": layer_id, "module": name, "shape": json.dumps(original_shape),
                "parameter_count": int(weight.numel()), "weight_frobenius_norm": float(torch.linalg.vector_norm(weight)),
                "spectral_norm": float(singular.max()) if len(singular) else 0.0,
                "effective_rank_entropy_singular_values": effective_rank,
                "bias_norm": float(torch.linalg.vector_norm(module.bias.detach().float())) if module.bias is not None else None,
                "spectrum_length": len(singular),
                "weight_sha256": hashlib.sha256(weight.cpu().numpy().tobytes()).hexdigest(),
            }
            for rank in (16, 32, 64, 128):
                row[f"energy_r{rank}"] = float(cumulative[min(rank, len(cumulative)) - 1])
            for threshold in (0.9, 0.95, 0.99):
                row[f"rank_for_energy_{int(threshold*100)}"] = int(np.searchsorted(cumulative, threshold) + 1)
            summaries.append(row)
            for index, (sigma, cum) in enumerate(zip(singular, cumulative), 1):
                spectra.append({
                    "layer_id": layer_id, "module": name, "singular_index": index,
                    "singular_value": float(sigma), "squared_energy_fraction": float(sigma * sigma / (total_energy + 1e-30)),
                    "cumulative_energy": float(cum),
                })
    return summaries, spectra


def run_full_control() -> dict:
    predictor = p0.build_predictor("topk")
    predictor.eval()
    frame_state = {"frame": -1}
    events, generated, masks = [], {}, []
    condition_before = condition_after = None
    restore = install_layer_budget_selector(predictor, [256, 256, 256, 256], events, frame_state)
    import sam2.modeling.sam2_base as sb
    original_track_step = sb.SAM2Base.track_step

    def tracked_step(self, frame_idx, *args, **kwargs):
        frame_state["frame"] = frame_idx
        output = original_track_step(self, frame_idx, *args, **kwargs)
        stack = self.mem_info.get("mem_masks_stack", {}).get(0, [])
        if stack:
            generated[frame_idx] = [m.detach().cpu().numpy().copy() for m in stack[-1]]
        return output

    sb.SAM2Base.track_step = tracked_step
    try:
        with torch.inference_mode():
            state = predictor.init_state(video_path=str(VIDEO))
            predictor.add_new_points_or_box(inference_state=state, frame_idx=0, obj_id=p0.OBJ_ID, box=p0.BOX)
            for frame_idx, _, video_res_masks in predictor.propagate_in_video_wj(state, max_frame_num_to_track=17):
                masks.append((video_res_masks[0, 0] > 0).detach().cpu().numpy().copy())
                if frame_idx == 0:
                    condition = state["output_dict_per_obj"][0]["cond_frame_outputs"][0]
                    condition_before = condition["maskmem_features"].detach().cpu().contiguous().view(torch.uint16).numpy().copy()
            condition_after = condition["maskmem_features"].detach().cpu().contiguous().view(torch.uint16).numpy().copy()
    finally:
        sb.SAM2Base.track_step = original_track_step
        restore()
    actual = np.stack(masks)
    expected = np.load(P0_ROOT / "topk" / "video_res_masks.npz")["masks"]
    generated_checks = []
    for frame, layers in generated.items():
        path = P0_ROOT / "topk" / "masks" / f"gen_f{frame:03d}_o0.npz"
        if path.exists():
            reference = np.load(path)
            generated_checks.extend(np.array_equal(a, reference[f"layer{layer}"]) for layer, a in enumerate(layers))
    consumed_checks = []
    for event in events:
        reference = np.load(P0_ROOT / "topk" / "masks" / f"consume_f{event['frame']:03d}_o0_l{event['layer']}.npy")
        consumed_checks.append(hashlib.sha256(reference.tobytes(order="C")).hexdigest() == event["smr_mask_sha256"])
    checks = {
        "run_id": "topk_E0_layer_budgets_256", "frames": len(actual),
        "p0_final_masks_bitwise": bool(np.array_equal(actual, expected)),
        "generated_fifo_count": len(generated_checks), "generated_fifo_bitwise": bool(all(generated_checks) and len(generated_checks) == 64),
        "consumed_fifo_count": len(consumed_checks), "consumed_fifo_bitwise": bool(all(consumed_checks) and len(consumed_checks) == 44),
        "selector_event_count": len(events), "all_256_layers_use_original_path": all(e["original_path"] for e in events),
        "condition_memory_unmodified": bool(np.array_equal(condition_before, condition_after)),
        "condition_memory_sha256_before": sha256_array(condition_before), "condition_memory_sha256_after": sha256_array(condition_after),
    }
    del predictor, state
    torch.cuda.empty_cache()
    return checks


def run_frozen_budget_checks() -> list[dict]:
    """Validate four real F7 traces with budgets [128,192,160,256]."""
    predictor = p0.build_predictor("topk")
    predictor.eval()
    records = []
    budgets = (128, 192, 160, 256)
    try:
        with torch.inference_mode():
            for layer, budget in enumerate(budgets):
                case = load_frozen_case("topk", 7, layer)
                mask = np.load(P0_ROOT / "topk" / "masks" / f"consume_f007_o0_l{layer}.npy")
                history_counts = mask.reshape(5, 4096).sum(axis=1)
                status = __import__("json").loads((case["case_dir"] / "status.json").read_text(encoding="utf-8"))
                mapping_ok = int(mask.sum()) == status["mask_kept"] and int(history_counts.sum()) == status["mask_kept"]
                module = predictor.memory_attention.layers[layer].cross_attn_image
                full_out, _, probabilities = explicit_attention(
                    module, case["q"], case["k"], case["v"], return_probs=True,
                )
                reference = case["reference"]
                if budget == 256:
                    candidate = full_out
                    actual_nk = int(case["k"].shape[-2])
                    selected_count = 4096
                else:
                    token_mass = probabilities[0, 0, :, :4096].mean(dim=0).detach().cpu().numpy()
                    block_scores = token_mass[BLOCK_TOKENS].sum(axis=1)
                    blocks = select_scores(block_scores, budget)
                    token_indices = indices_from_blocks(blocks)
                    candidate, _, compact_probabilities = replay_selection(
                        module, case, token_indices, return_probs=True,
                    )
                    actual_nk = int(compact_probabilities.shape[-1])
                    selected_count = len(token_indices)
                expected_nk = int(case["k"].shape[-2]) - 4096 + budget * 16
                candidate_np = candidate.detach().cpu().numpy()
                reference_np = reference.detach().cpu().numpy()
                records.append({
                    "case": f"topk_f007_l{layer}", "layer": layer, "block_budget": budget,
                    "selected_token_count": selected_count, "actual_nk": actual_nk,
                    "expected_nk": expected_nk, "nk_reduced_by": int(case["k"].shape[-2]) - actual_nk,
                    "history_frame_token_counts": history_counts.tolist(),
                    "history_mask_mapping_ok": bool(mapping_ok),
                    "finite_output": bool(np.isfinite(candidate_np).all()),
                    "relative_l2_to_frozen_reference": float(
                        np.linalg.norm(candidate_np - reference_np) / (np.linalg.norm(reference_np) + 1e-12)
                    ),
                    "full_path_bitwise_reference": bool(np.array_equal(candidate_np, reference_np)) if budget == 256 else None,
                    "status": "PASS" if (
                        mapping_ok and actual_nk == expected_nk and selected_count == budget * 16
                        and np.isfinite(candidate_np).all()
                        and (budget != 256 or np.array_equal(candidate_np, reference_np))
                    ) else "FAIL",
                })
                del case, probabilities, full_out, candidate, reference
                if budget != 256:
                    del compact_probabilities
                torch.cuda.empty_cache()
    finally:
        del predictor
        torch.cuda.empty_cache()
    return records


def run_online_mixed_budget_check() -> dict:
    """Exercise [128,192,160,256] only at F7 on the actual video path."""
    predictor = p0.build_predictor("topk")
    predictor.eval()
    frame_state = {"frame": -1}
    events, outputs = [], []
    full_module = predictor.memory_attention.layers[3].cross_attn_image
    original_full_forward = full_module.forward
    captured = {}

    def capture_full(*args, **kwargs):
        result = original_full_forward(*args, **kwargs)
        if frame_state["frame"] == 7:
            captured["output"] = result[0].detach().clone()
            recomputed = original_full_forward(*args, **kwargs)[0]
            captured["direct_recompute_bitwise"] = bool(torch.equal(recomputed, result[0]))
            captured["direct_recompute_maxabs"] = float((recomputed - result[0]).abs().max())
        return result

    full_module.forward = capture_full
    restore = install_layer_budget_selector(
        predictor, [128, 192, 160, 256], events, frame_state,
        oracle_method="O1", active_frames={7}, output_sink=outputs,
    )
    import sam2.modeling.sam2_base as sb
    original_track_step = sb.SAM2Base.track_step

    def tracked_step(self, frame_idx, *args, **kwargs):
        frame_state["frame"] = frame_idx
        return original_track_step(self, frame_idx, *args, **kwargs)

    sb.SAM2Base.track_step = tracked_step
    try:
        with torch.inference_mode():
            state = predictor.init_state(video_path=str(VIDEO))
            predictor.add_new_points_or_box(inference_state=state, frame_idx=0, obj_id=p0.OBJ_ID, box=p0.BOX)
            for _ in predictor.propagate_in_video_wj(state, max_frame_num_to_track=7):
                pass
            if not captured:
                raise RuntimeError("F7 full-layer input was not captured")
            direct_bitwise = captured["direct_recompute_bitwise"]
    finally:
        sb.SAM2Base.track_step = original_track_step
        restore()
        full_module.forward = original_full_forward
    target_events = [event for event in events if event["frame"] == 7]
    target_outputs = [record for record in outputs if record["frame"] == 7]
    budgets = [128, 192, 160, 256]
    event_checks = []
    for event, budget in zip(target_events, budgets):
        expected_nk = event["non_conditioning_tokens"] + budget * 16
        event_checks.append({
            "layer": event["layer"], "block_budget": event["block_budget"],
            "pre_smr_input_nk": event["pre_smr_input_nk"],
            "history_token_count": event["history_token_count"],
            "actual_nk": event["actual_nk"], "expected_nk": expected_nk,
            "original_path": event["original_path"],
            "oracle_probe_count": event.get("oracle_full_attention_probes", 0),
            "ok": event["block_budget"] == budget and event["actual_nk"] == expected_nk
                 and event["original_path"] == (budget == 256)
                 and event.get("oracle_full_attention_probes", 0) == (0 if budget == 256 else 1),
        })
    finite_outputs = len(target_outputs) == 4 and all(np.isfinite(record["output"]).all() for record in target_outputs)
    sink_full = next((record["output"] for record in target_outputs if record["layer"] == 3), None)
    sink_bitwise = sink_full is not None and np.array_equal(sink_full, captured["output"].detach().cpu().numpy())
    result = {
        "run_id": "topk_O1_F7_budgets_128_192_160_256", "event_count": len(events),
        "target_event_count": len(target_events), "events": event_checks,
        "finite_outputs": bool(finite_outputs), "full_layer_direct_recompute_bitwise": direct_bitwise,
        "full_layer_output_sink_bitwise": bool(sink_bitwise),
        "status": "PASS" if (
            len(events) == 4 and len(target_events) == 4 and all(item["ok"] for item in event_checks)
            and finite_outputs and direct_bitwise and sink_bitwise
        ) else "FAIL",
    }
    del predictor, state, outputs, captured
    torch.cuda.empty_cache()
    return result


def build_evidence() -> list[dict]:
    paths = [CHECKPOINT, *sorted(VIDEO.glob("*.jpg")), HERE / "EXPERIMENT_PROTOCOL.md"]
    paths += [ROOT / spec[0] for spec in SOURCE_SPECS]
    for policy, frame, layer in CASES:
        directory = DYNAMIC_ROOT / case_name(policy, frame, layer)
        paths += [directory / "status.json", directory / "ref_0.bin"]
        paths += [directory / f"trace_input_{index}.npy" for index in range(3)]
    rows = []
    for path in paths:
        rows.append({
            "path": path.relative_to(ROOT).as_posix(), "bytes": path.stat().st_size,
            "sha256": sha256_file(path), "access": "read_only_input" if HERE not in path.parents else "experiment_protocol",
        })
    return rows


def main() -> None:
    started = time.time()
    validate_budgets([256, 192, 160, 128])
    predictor = p0.build_predictor("topk")
    predictor.eval()
    architecture, audit = architecture_audit(predictor)
    weights, spectra = weight_records(predictor)
    write_csv(SUMMARY / "layer_architecture.csv", architecture)
    write_json(SUMMARY / "source_audit.json", audit)
    write_csv(SUMMARY / "weight_summary.csv", weights)
    write_csv(SUMMARY / "weight_singular_values.csv", spectra)
    del predictor
    torch.cuda.empty_cache()

    sources = []
    for path, lines, scope in SOURCE_SPECS:
        absolute = ROOT / path
        sources.append({"path": path, "lines": lines, "scope": scope, "sha256": sha256_file(absolute)})
    write_json(SUMMARY / "source_files.json", sources)
    control = run_full_control()
    write_json(CORRECTNESS / "phase_a_full_control.json", control)
    frozen_budgets = run_frozen_budget_checks()
    online_budgets = run_online_mixed_budget_check()
    write_json(CORRECTNESS / "phase_a_frozen_budget_checks.json", frozen_budgets)
    write_json(CORRECTNESS / "phase_a_online_budget_check.json", online_budgets)
    evidence = build_evidence()
    write_csv(HERE / "evidence_hashes.csv", evidence)
    env = environment()
    write_json(HERE / "environment.txt", env)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    branch = subprocess.check_output(["git", "branch", "--show-current"], cwd=ROOT, text=True).strip()
    write_json(HERE / "run_meta.json", {
        "experiment": "V3-MVP02", "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_branch": branch, "git_head_at_phase_a": head,
        "base_commit": "e6b330e5eb49ba955982d806d0b70f757f08a3d4",
        "target_remote": "https://github.com/Iraexile/EfficientSAM2_huawei_deploy.git",
        "scope": "Phases A/B/C only; Phase D not authorized", "environment": env,
        "evidence_input_count": len(evidence), "ground_truth_available": False,
    })
    valid = all(control[key] for key in (
        "p0_final_masks_bitwise", "generated_fifo_bitwise", "consumed_fifo_bitwise",
        "all_256_layers_use_original_path", "condition_memory_unmodified",
    )) and len(architecture) == 4 and len(weights) == 52 \
        and all(record["status"] == "PASS" for record in frozen_budgets) \
        and online_budgets["status"] == "PASS"
    validation = {
        "phase": "A", "status": "PASS" if valid else "FAIL",
        "layer_count": 4, "weight_module_rows": len(weights), "spectrum_rows": len(spectra),
        "supported_budget_probe": [256, 192, 160, 128], "full_control": control,
        "frozen_budget_cases": frozen_budgets, "online_mixed_budget": online_budgets,
        "phase_d": "NOT EXECUTED / NOT AUTHORIZED", "environment": env,
        "wall_time_s_quality_only_not_profiling": time.time() - started,
    }
    write_json(HERE / "validation_summary.json", validation)
    print(json.dumps({
        "phase": "A", "status": validation["status"], "weight_rows": len(weights),
        "control": control, "frozen_budgets": frozen_budgets, "online_budgets": online_budgets,
    }, indent=2), flush=True)
    if not valid:
        raise SystemExit("Phase A validation failed")


if __name__ == "__main__":
    main()
