"""Validate the single authoritative 4x4 Block/Token/RoPE contract.

This is an index-level unit test with deterministic tensors, not a formal video
replay. Formal Phase A inputs are captured separately from causal DAVIS runs.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import sys
from datetime import datetime, timezone

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WORKSPACE = ROOT.parents[2]
SM = WORKSPACE / "pc" / "structured_memory"
VENDOR = WORKSPACE / "pc" / "vendor" / "Efficient-SAM2"
sys.path.insert(0, str(VENDOR))
sys.path.insert(0, str(SM))

from v3_layer_sensitivity.src.block_selection import (  # noqa: E402
    BLOCK_TOKENS,
    NUM_BLOCKS,
    NUM_TOKENS,
    TOKEN_TO_BLOCK,
    indices_from_blocks,
)
import p0_smr_trace as p0  # noqa: E402,F401  # installs the training-only wandb stub
from build_model.window_bypass import apply_rotary_enc_prune  # noqa: E402
from sam2.modeling.position_encoding import apply_rotary_enc, compute_axial_cis  # noqa: E402

OUT = ROOT / "results" / "block_contract"
EVENTS = (
    WORKSPACE / "pc" / "structured_memory" / "v3_feasibility_first" /
    "results" / "raw" / "track_a" / "U50" / "bike-packing" / "selection_events.json"
)
PROTOCOL = ROOT / "configs" / "protocol.json"
AUTHORITATIVE_SOURCE = SM / "v3_layer_sensitivity" / "src" / "block_selection.py"
LEGACY_SOURCE = SM / "v3_feasibility_first" / "src" / "export_track_b.py"
NUM_POINTERS = 28
ORIGINAL_ROPE_TOKENS = 28672
HISTORY_START = 4096
HISTORY_END = 24576


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def legacy_indices(block_ids: np.ndarray) -> np.ndarray:
    return (
        np.asarray(block_ids, dtype=np.int64)[:, None] * 16
        + np.arange(16, dtype=np.int64)[None, :]
    ).reshape(-1)


def load_bike_blocks() -> list[np.ndarray]:
    events = json.loads(EVENTS.read_text(encoding="utf-8"))
    selected = [
        event for event in events
        if event.get("event") == "condition_select"
        and event.get("frame") == 7
        and event.get("obj_idx") == 0
        and event.get("object_id") == 1
    ]
    selected.sort(key=lambda event: event["layer"])
    if [event["layer"] for event in selected] != [0, 1, 2, 3]:
        raise AssertionError("Expected exactly four bike-packing F7 object-1 events")
    blocks = [np.asarray(event["block_ids"], dtype=np.int64) for event in selected]
    if any(len(ids) != 128 or len(np.unique(ids)) != 128 for ids in blocks):
        raise AssertionError("Historical bike F7 selection is not U50")
    return blocks


def validate_spatial_blocks() -> list[dict]:
    if BLOCK_TOKENS.shape != (256, 16):
        raise AssertionError(f"Unexpected BLOCK_TOKENS shape: {BLOCK_TOKENS.shape}")
    flat = BLOCK_TOKENS.reshape(-1)
    if not np.array_equal(np.sort(flat), np.arange(NUM_TOKENS)):
        raise AssertionError("Blocks do not cover each of the 4096 tokens exactly once")
    rows = []
    grid = np.arange(NUM_TOKENS, dtype=np.int64).reshape(64, 64)
    for block_id in range(NUM_BLOCKS):
        block_y, block_x = divmod(block_id, 16)
        expected = grid[
            block_y * 4:(block_y + 1) * 4,
            block_x * 4:(block_x + 1) * 4,
        ].reshape(-1)
        actual = BLOCK_TOKENS[block_id]
        if not np.array_equal(actual, expected):
            raise AssertionError(f"Block {block_id} is not a row-major spatial 4x4 region")
        if not np.array_equal(indices_from_blocks(np.array([block_id])), expected):
            raise AssertionError(f"Authoritative indices disagree for Block {block_id}")
        ys, xs = np.divmod(actual, 64)
        if not (np.array_equal(np.unique(ys), np.arange(block_y * 4, block_y * 4 + 4))
                and np.array_equal(np.unique(xs), np.arange(block_x * 4, block_x * 4 + 4))):
            raise AssertionError(f"Block {block_id} lacks four adjacent rows/columns")
        if np.any(TOKEN_TO_BLOCK[actual] != block_id):
            raise AssertionError(f"Token-to-Block reverse lookup failed for Block {block_id}")
        rows.append({
            "block_id": block_id,
            "block_y": block_y,
            "block_x": block_x,
            "y_min": int(ys.min()),
            "y_max": int(ys.max()),
            "x_min": int(xs.min()),
            "x_max": int(xs.max()),
            "token_ids": " ".join(str(int(value)) for value in actual),
        })
    for invalid in (np.array([0, 0]), np.array([-1]), np.array([256])):
        try:
            indices_from_blocks(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Invalid Block IDs were accepted: {invalid}")
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compare_legacy(blocks: list[np.ndarray]) -> tuple[list[dict], list[dict]]:
    summaries = []
    token_rows = []
    for layer, ids in enumerate(blocks):
        authoritative = indices_from_blocks(ids)
        legacy = legacy_indices(ids)
        auth_set = set(map(int, authoritative))
        legacy_set = set(map(int, legacy))
        intersection = auth_set & legacy_set
        summaries.append({
            "sequence": "bike-packing",
            "frame": 7,
            "obj_idx": 0,
            "object_id": 1,
            "layer": layer,
            "block_count": len(ids),
            "token_count": len(authoritative),
            "legacy_equals_authoritative": bool(np.array_equal(legacy, authoritative)),
            "intersection_tokens": len(intersection),
            "legacy_only_tokens": len(legacy_set - auth_set),
            "authoritative_only_tokens": len(auth_set - legacy_set),
            "legacy_token_sha256": sha256_bytes(legacy.tobytes(order="C")),
            "authoritative_token_sha256": sha256_bytes(authoritative.tobytes(order="C")),
            "block_ids_sha256": sha256_bytes(ids.tobytes(order="C")),
        })
        for token_id in sorted(auth_set | legacy_set):
            token_rows.append({
                "layer": layer,
                "token_id": token_id,
                "token_y": token_id // 64,
                "token_x": token_id % 64,
                "in_legacy": int(token_id in legacy_set),
                "in_authoritative": int(token_id in auth_set),
                "membership": (
                    "both" if token_id in intersection
                    else "legacy_only" if token_id in legacy_set
                    else "authoritative_only"
                ),
            })
    if any(row["legacy_equals_authoritative"] for row in summaries):
        raise AssertionError("Legacy and authoritative mappings unexpectedly matched")
    return summaries, token_rows


def pack_keys(
    original: torch.Tensor,
    condition_tokens: np.ndarray,
    history_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    condition = torch.as_tensor(condition_tokens, dtype=torch.long)
    condition_part = original.index_select(2, condition)
    history_part = original[:, :, HISTORY_START:HISTORY_END].index_select(
        2, torch.nonzero(history_mask, as_tuple=False).flatten()
    )
    tail = original[:, :, HISTORY_END:]
    packed = torch.cat((condition_part, history_part, tail), dim=2)
    condition_mask = torch.zeros(NUM_TOKENS, dtype=torch.bool)
    condition_mask[condition] = True
    combined_mask = torch.cat((condition_mask, history_mask))
    original_ids = np.concatenate((
        condition_tokens,
        HISTORY_START + np.nonzero(history_mask.numpy())[0],
        np.arange(HISTORY_END, original.shape[2], dtype=np.int64),
    ))
    if packed.shape[2] != len(original_ids):
        raise AssertionError("Packed IDs and Tensor lengths disagree")
    return packed, combined_mask, original_ids


def validate_rope_and_tails(blocks: list[np.ndarray]) -> dict:
    torch.manual_seed(20261205)
    torch.set_grad_enabled(False)
    freqs = compute_axial_cis(dim=64, end_x=64, end_y=64, theta=10000.0)
    for block_id in range(NUM_BLOCKS):
        token_ids = BLOCK_TOKENS[block_id]
        selected = freqs[torch.from_numpy(token_ids)]
        if not torch.equal(selected, freqs[torch.from_numpy(indices_from_blocks(np.array([block_id])))]):
            raise AssertionError(f"RoPE coordinates changed for Block {block_id}")
        ys, xs = np.divmod(token_ids, 64)
        if not np.array_equal(selected, freqs.reshape(64, 64, -1)[ys, xs]):
            raise AssertionError(f"RoPE y/x provenance failed for Block {block_id}")

    query = torch.randn(1, 1, 4096, 64) * 0.1
    original = torch.randn(1, 1, ORIGINAL_ROPE_TOKENS + NUM_POINTERS, 64) * 0.1
    history_mask = torch.arange(HISTORY_END - HISTORY_START) % 17 == 0
    query_full, key_full_rope = apply_rotary_enc(
        query, original[:, :, :ORIGINAL_ROPE_TOKENS],
        freqs_cis=freqs, repeat_freqs_k=True,
    )
    key_full = torch.cat((key_full_rope, original[:, :, ORIGINAL_ROPE_TOKENS:]), dim=2)

    all_blocks = np.arange(NUM_BLOCKS, dtype=np.int64)
    e0_packed, e0_mask, e0_ids = pack_keys(original, indices_from_blocks(all_blocks), history_mask)
    _, e0_rope = apply_rotary_enc_prune(
        query, e0_packed[:, :, :-NUM_POINTERS], freqs_cis=freqs,
        repeat_freqs_k=True, prune_mask=e0_mask, N_k=ORIGINAL_ROPE_TOKENS,
        MTP_id_st=0, MTP_id_ed=HISTORY_END,
    )
    e0_actual = torch.cat((e0_rope, e0_packed[:, :, -NUM_POINTERS:]), dim=2)
    e0_expected = key_full.index_select(2, torch.from_numpy(e0_ids))
    if not torch.equal(e0_actual, e0_expected):
        raise AssertionError("E0 SMR replay differs from original-coordinate full RoPE")

    layer_records = []
    e0_tail = e0_packed[:, :, 4096:]
    for layer, block_ids in enumerate(blocks):
        token_ids = indices_from_blocks(block_ids)
        packed, combined_mask, original_ids = pack_keys(original, token_ids, history_mask)
        query_pruned, key_rope = apply_rotary_enc_prune(
            query, packed[:, :, :-NUM_POINTERS], freqs_cis=freqs,
            repeat_freqs_k=True, prune_mask=combined_mask, N_k=ORIGINAL_ROPE_TOKENS,
            MTP_id_st=0, MTP_id_ed=HISTORY_END,
        )
        actual = torch.cat((key_rope, packed[:, :, -NUM_POINTERS:]), dim=2)
        expected = key_full.index_select(2, torch.from_numpy(original_ids))
        if not torch.equal(query_pruned, query_full):
            raise AssertionError(f"Query RoPE changed at U50 L{layer}")
        max_abs = float((actual - expected).abs().max())
        if max_abs != 0.0:
            raise AssertionError(f"U50 L{layer} RoPE mismatch: {max_abs}")
        if not torch.equal(packed[:, :, len(token_ids):], e0_tail):
            raise AssertionError(f"U50 L{layer} changed history/recent/pointer values")
        if not np.array_equal(original_ids[len(token_ids):], e0_ids[4096:]):
            raise AssertionError(f"U50 L{layer} changed non-conditioning Token IDs")
        if not torch.equal(packed[:, :, -NUM_POINTERS:], original[:, :, -NUM_POINTERS:]):
            raise AssertionError(f"U50 L{layer} changed Object Pointers")
        layer_records.append({
            "layer": layer,
            "condition_tokens": len(token_ids),
            "history_tokens": int(history_mask.sum()),
            "recent_tokens": 4096,
            "object_pointer_tokens": NUM_POINTERS,
            "post_smr_nk": int(packed.shape[2]),
            "rope_max_absolute_error": max_abs,
            "nonconditioning_tail_bitwise_equal_to_e0": True,
            "object_pointers_bitwise_equal_to_original": True,
        })
    return {
        "all_256_blocks_use_original_row_major_coordinates": True,
        "query_rope_bitwise_equal": True,
        "e0_controlled_smr_bitwise_equal": True,
        "layers": layer_records,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {
        "contract_id": "V3-MVP05-block-token-rope-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "test_tensor_provenance": "deterministic synthetic unit-test tensors only; not formal Phase A video inputs",
        "source_sha256": {
            str(PROTOCOL.relative_to(WORKSPACE)): sha256_file(PROTOCOL),
            str(AUTHORITATIVE_SOURCE.relative_to(WORKSPACE)): sha256_file(AUTHORITATIVE_SOURCE),
            str(LEGACY_SOURCE.relative_to(WORKSPACE)): sha256_file(LEGACY_SOURCE),
        },
    }
    try:
        block_rows = validate_spatial_blocks()
        blocks = load_bike_blocks()
        legacy_summary, legacy_tokens = compare_legacy(blocks)
        rope = validate_rope_and_tails(blocks)
        write_csv(OUT / "block_token_mapping.csv", block_rows)
        write_csv(OUT / "legacy_vs_authoritative_summary.csv", legacy_summary)
        write_csv(OUT / "legacy_vs_authoritative_tokens.csv", legacy_tokens)
        summary.update({
            "status": "PASS",
            "blocks_validated": NUM_BLOCKS,
            "tokens_covered_exactly_once": NUM_TOKENS,
            "tokens_per_block": 16,
            "legacy_mapping_equivalent": False,
            "legacy_comparison": legacy_summary,
            "rope_and_tail": rope,
        })
    except Exception as error:
        summary.update({"status": "FAIL", "error": f"{type(error).__name__}: {error}"})
        (OUT / "contract_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        raise
    (OUT / "contract_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
