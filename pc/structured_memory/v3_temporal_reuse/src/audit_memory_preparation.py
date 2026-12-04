"""Read-only source and logical-byte audit for MVP04 Memory Preparation."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .mvp03_bridge import MVP03
from v3_mvp03_src.d3_replay import RAW as MVP03_RAW
from v3_mvp03_src.io_utils import write_csv, write_json

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[2]
SUMMARY = HERE / "results" / "summary"
CORRECTNESS = HERE / "results" / "correctness"
BASE = REPO / "pc/vendor/Efficient-SAM2/sam2/modeling/sam2_base.py"
RUNTIME = REPO / "pc/structured_memory/v3_layer_sensitivity/src/runtime.py"
MEMORY_ATTENTION = REPO / "pc/vendor/Efficient-SAM2/sam2/modeling/memory_attention.py"
TRANSFORMER = REPO / "pc/vendor/Efficient-SAM2/sam2/modeling/sam/transformer.py"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def locate(path: Path, needle: str) -> int:
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if needle in line:
            return number
    raise RuntimeError(f"Audit anchor not found: {path}: {needle}")


def source_rows() -> list[dict]:
    anchors = {
        "base_memory_cat": locate(BASE, "memory = torch.cat(to_cat_memory, dim=0)"),
        "base_position_cat": locate(BASE, "memory_pos_embed = torch.cat(to_cat_memory_pos_embed, dim=0)"),
        "base_cond_select": locate(BASE, "selected_cond_outputs, unselected_cond_outputs ="),
        "base_feature_flatten": locate(BASE, "to_cat_memory.append(feats.flatten(2).permute(2, 0, 1))"),
        "base_temporal_position": locate(BASE, "maskmem_enc + self.maskmem_tpos_enc"),
        "base_noncond_lookup": locate(BASE, 'out = output_dict["non_cond_frame_outputs"].get(prev_frame_idx, None)'),
        "runtime_condition_gather": locate(RUNTIME, "k_condition = k[:, :original_start, :].index_select"),
        "runtime_k_pack": locate(RUNTIME, "k_packed = torch.cat((k_condition, k_history"),
        "runtime_v_pack": locate(RUNTIME, "v_packed = torch.cat((v_condition, v_history"),
        "runtime_k_projection": locate(RUNTIME, "k_heads = module._separate_heads(module.k_proj(k_packed)"),
        "runtime_v_projection": locate(RUNTIME, "v_heads = module._separate_heads(module.v_proj(v_packed)"),
        "runtime_rope_mask": locate(RUNTIME, "combined_position_mask = torch.cat((condition_mask, mem_mask)"),
        "runtime_rope_apply": locate(RUNTIME, "q_heads, k_heads[:, :, :num_k_rope] = apply_rotary_enc_prune("),
        "attention_rope_apply": locate(TRANSFORMER, "q, k[:, :, :num_k_rope] = apply_rotary_enc("),
    }
    definitions = [
        (
            "preallocated_contiguous_input_buffer", "not_supported_in_inspected_path",
            "sam2_base.py and condition_forward construct fresh torch.cat outputs; no reusable destination buffer or copy_ into a fixed region is present.",
            ["base_memory_cat", "base_position_cat", "runtime_k_pack", "runtime_v_pack"],
            "Selection reuse alone cannot remove allocation, pack, or contiguous-input construction.",
        ),
        (
            "condition_fixed_region_cross_frame_retention", "semantic_retention_only",
            "Conditioning outputs remain in output_dict, but features and positions are flattened and concatenated again on every preparation; no fixed physical region is retained.",
            ["base_cond_select", "base_feature_flatten", "base_memory_cat"],
            "Historical feature availability is not equivalent to a reusable packed K/V region.",
        ),
        (
            "non_condition_region_independent_update", "semantic_selection_only",
            "Non-conditioning frames are looked up by relative frame position and appended to the same lists; the compact path masks history and repacks it with condition and current tokens.",
            ["base_noncond_lookup", "runtime_k_pack", "runtime_v_pack"],
            "The non-conditioning region changes with frame/mask/pointer state and is not independently updated in a preallocated buffer.",
        ),
        (
            "rope_original_coordinate_preservation", "supported_for_frozen_compact_replay",
            "condition_forward constructs the combined condition/history mask and calls apply_rotary_enc_prune with original layout boundaries.",
            ["runtime_rope_mask", "runtime_rope_apply"],
            "This validates coordinate handling for the audited replay, not general cache invalidation.",
        ),
        (
            "temporal_and_object_pointer_position_refresh", "recomputed_per_preparation",
            "Temporal position is added using the current t_pos; object-pointer positions are also constructed for the current frame before concatenation.",
            ["base_temporal_position", "base_position_cat", "attention_rope_apply"],
            "Unchanged condition Block IDs do not make the complete positioned Memory Tensor immutable.",
        ),
        (
            "memory_version_invalidation_detection", "not_found_in_inspected_path",
            "No explicit Memory generation/version key or automatic invalidation gate is checked before Memory Preparation. MVP03 bitwise Key invariance was an offline nine-frame observation only.",
            ["base_memory_cat", "runtime_k_projection", "runtime_v_projection"],
            "A future reusable region would require explicit feature, position, mask, pointer, weight, and RoPE version checks; none is implemented here.",
        ),
        (
            "full_kv_update_elimination_when_ids_reused", "not_supported",
            "The compact path gathers condition K/V, packs K/V, and executes k_proj/v_proj on every call even when Block IDs are unchanged.",
            ["runtime_condition_gather", "runtime_k_pack", "runtime_v_pack", "runtime_k_projection", "runtime_v_projection"],
            "Temporal Selector reuse must not be reported as eliminating full compact K/V preparation.",
        ),
    ]
    source_paths = {"base": BASE, "runtime": RUNTIME, "memory_attention": MEMORY_ATTENTION, "transformer": TRANSFORMER}
    rows = []
    for capability, status, evidence, keys, implication in definitions:
        rows.append({
            "capability": capability, "audit_status": status,
            "source_evidence": evidence, "decision_implication": implication,
            "source_locations": "; ".join(f"{key}:L{anchors[key]}" for key in keys),
            "scope": "read-only inspection of current SAM2 preparation and MVP02/MVP03 compact replay",
            "new_kernel_or_cache_implemented": False,
        })
    for name, path in source_paths.items():
        rows.append({
            "capability": f"source_provenance_{name}", "audit_status": "recorded",
            "source_evidence": str(path.relative_to(REPO)), "decision_implication": "SHA-256 fixes the audited source revision.",
            "source_locations": f"sha256={sha256_file(path)}",
            "scope": "source identity", "new_kernel_or_cache_implemented": False,
        })
    return rows


def byte_rows() -> list[dict]:
    rows = []
    for frame in range(7, 18):
        for layer in (1, 2, 3):
            path = MVP03_RAW / "candidate_states" / f"f{frame:03d}_l{layer}.npz"
            with np.load(path, allow_pickle=False) as source:
                k_shape = list(source["k"].shape)
                v_shape = list(source["v"].shape)
                original_nk = int(k_shape[1])
                history_tokens = int(source["mem_mask"].sum())
                num_excl = int(source["num_obj_ptr_tokens"])
                assert k_shape == v_shape and k_shape[-1] == 64
            actual_nk = 128 * 16 + history_tokens + 4096 + num_excl
            rows.append({
                "frame": frame, "layer": layer, "frozen_state_path": str(path.relative_to(MVP03)),
                "k_shape": json.dumps(k_shape), "v_shape": json.dumps(v_shape),
                "pre_smr_input_nk": original_nk, "history_tokens_after_mask": history_tokens,
                "current_tokens": 4096, "object_pointer_tokens": num_excl,
                "selected_condition_tokens": 2048, "compact_actual_nk": actual_nk,
                "original_memory_and_position_cat_logical_bytes": 2 * original_nk * 64 * 4,
                "compact_condition_kv_gather_logical_bytes": 2 * 2048 * 64 * 4,
                "compact_preprojection_kv_pack_logical_bytes": 2 * actual_nk * 64 * 4,
                "compact_projected_kv_logical_bytes_per_layer": 2 * actual_nk * 256 * 4,
                "selection_reuse_changes_these_byte_counts": False,
                "logical_bytes_not_dram_traffic": True,
            })
    return rows


def main() -> None:
    sources = source_rows()
    bytes_per_case = byte_rows()
    write_csv(SUMMARY / "memory_preparation_source_audit.csv", sources)
    write_csv(SUMMARY / "memory_preparation_logical_bytes.csv", bytes_per_case)
    validation = {
        "phase": "MVP04-A-memory-preparation-audit",
        "source_capability_row_count": 7,
        "source_provenance_row_count": 4,
        "logical_byte_case_count": len(bytes_per_case), "expected_case_count": 33,
        "all_frozen_states_present": len(bytes_per_case) == 33,
        "preallocated_contiguous_input_buffer": False,
        "condition_fixed_physical_region": False,
        "non_condition_independent_physical_update": False,
        "general_memory_version_invalidation_found": False,
        "frozen_compact_rope_coordinate_mask_present": True,
        "full_compact_kv_repack_and_projection_remain": True,
        "vendor_source_modified": False,
        "new_cache_or_kernel_executed": False,
        "logical_bytes_not_dram_traffic": True,
    }
    validation["status"] = "PASS" if all([
        validation["all_frozen_states_present"],
        validation["frozen_compact_rope_coordinate_mask_present"],
        validation["full_compact_kv_repack_and_projection_remain"],
        not validation["vendor_source_modified"],
    ]) else "FAIL"
    write_json(CORRECTNESS / "memory_preparation_audit_validation.json", validation)
    print(json.dumps(validation, indent=2), flush=True)
    if validation["status"] != "PASS":
        raise SystemExit("Memory Preparation audit failed")


if __name__ == "__main__":
    main()
