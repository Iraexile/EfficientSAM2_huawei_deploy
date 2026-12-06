"""Read existing Phase C.2 F0/F7 assets; do not run a model or device.

Example:
  python validate_real_f7.py --reference-dir PATH/phase_c2/dog-agility/reference/R2
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from block_major import (
    BLOCK_LOGICAL_IDS,
    COMPACT_TOKENS,
    LOGICAL_TO_SLOT,
    SLOT_TO_LOGICAL,
    TOKEN_COUNT,
    BlockMajorBank,
    FixedCompactBuffer,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def exact(actual: np.ndarray, expected: np.ndarray, label: str) -> None:
    if actual.shape != expected.shape or actual.dtype != expected.dtype or not np.array_equal(
        actual.view(np.uint32), expected.view(np.uint32)
    ):
        raise AssertionError(f"bitwise mismatch: {label}")


def validate(reference_dir: Path) -> dict:
    f0_source = reference_dir / "F00" / "memory_encoder_fp32.npy"
    f0_stored = reference_dir / "F00_memory_encoder_o0.npy"
    events_path = reference_dir / "events.json"
    source = np.load(f0_source, allow_pickle=False)
    stored = np.load(f0_stored, allow_pickle=False)
    if source.shape != stored.shape or source.shape != (1, 64, 64, 64):
        raise AssertionError("F0 source/stored Memory Encoder shape mismatch")
    bank = BlockMajorBank(source)
    if bank.blocks.shape != (256, 16, 64) or bank.blocks.strides != (4096, 256, 4):
        raise AssertionError("Block-major storage is not a contiguous 4 KiB/block layout")
    np.testing.assert_array_equal(SLOT_TO_LOGICAL[LOGICAL_TO_SLOT], np.arange(TOKEN_COUNT))
    np.testing.assert_array_equal(LOGICAL_TO_SLOT[SLOT_TO_LOGICAL], np.arange(TOKEN_COUNT))
    baseline = stored[0].transpose(1, 2, 0).reshape(TOKEN_COUNT, 64).copy()
    exact(bank.strict_full_frame(), baseline, "all 4096 F0 tokens")
    events = json.loads(events_path.read_text(encoding="utf-8"))
    selected = {int(event["layer"]): np.asarray(event["block_ids"], dtype=np.int64)
                for event in events if int(event.get("frame", -1)) == 7}
    if set(selected) != set(range(4)):
        raise AssertionError("expected one F7 selection per layer")
    buffer = FixedCompactBuffer()
    backing_id = id(buffer.features)
    layer_results = []
    for layer in range(4):
        block_ids = selected[layer]
        if block_ids.shape != (128,) or len(np.unique(block_ids)) != 128:
            raise AssertionError(f"invalid F7 L{layer} Block IDs")
        block_ids_before = block_ids.copy()
        block_values, block_logical = buffer.fill(bank, block_ids, order="block")
        expected_block_logical = BLOCK_LOGICAL_IDS[block_ids].reshape(-1)
        np.testing.assert_array_equal(block_logical, expected_block_logical)
        exact(block_values, baseline[expected_block_logical], f"F7 L{layer} Block Order")
        block_read_sha256 = hashlib.sha256(block_values.tobytes(order="C")).hexdigest()
        strict_values, strict_logical = buffer.fill(bank, block_ids, order="strict")
        expected_strict_logical = np.sort(expected_block_logical)
        np.testing.assert_array_equal(strict_logical, expected_strict_logical)
        exact(strict_values, baseline[expected_strict_logical], f"F7 L{layer} Strict Order")
        # Align Block Order by original ID, with no feature arithmetic.
        order = np.argsort(expected_block_logical, kind="stable")
        np.testing.assert_array_equal(expected_block_logical[order], strict_logical)
        exact(baseline[expected_block_logical][order], strict_values,
              f"F7 L{layer} Block-to-Strict alignment")
        np.testing.assert_array_equal(block_ids, block_ids_before)
        if id(buffer.features) != backing_id or buffer.count != COMPACT_TOKENS:
            raise AssertionError("Compact Buffer changed capacity/backing")
        layer_results.append({
            "layer": layer, "selected_blocks": 128, "selected_tokens": COMPACT_TOKENS,
            "strict_and_block_aligned_bitwise": True,
            "block_order_sha256": block_read_sha256,
            "strict_order_sha256": hashlib.sha256(strict_values.tobytes(order="C")).hexdigest(),
        })
    return {
        "status": "PASS", "scope": "PC F0 storage and real F7 fixed selections only",
        "source_commit": "f90cda717d4eafdda9bf111e836a4f9cdbd51a59",
        "reference_sha256": {
            "F00/memory_encoder_fp32.npy": sha256(f0_source),
            "F00_memory_encoder_o0.npy": sha256(f0_stored),
            "events.json": sha256(events_path),
        },
        "mapping_tokens": TOKEN_COUNT,
        "bank_shape": [256, 16, 64], "bank_strides_bytes": [4096, 256, 4],
        "bank_dtype": "float32 containing BF16-RNE-rounded values",
        "compact_capacity_tokens": COMPACT_TOKENS,
        "compact_capacity_bytes": int(buffer.features.nbytes),
        "compact_scratch_bytes": int(buffer._scratch.nbytes),
        "layers": layer_results,
        "device_run": False, "performance_claim": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = validate(args.reference_dir)
    rendered = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
