"""Export fixed-ID Track B replay graphs and deterministic FP32 golden cases.

The selected conditioning blocks come from Track A bike-packing F7 object 1.
The original SMR history positions were not persisted in Track A; a declared,
deterministic history-position replay is used for all configurations. These are
shape/weight/backend hardware diagnostics, not online DAVIS equivalence runs.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WORKSPACE = ROOT.parents[2]
SM = WORKSPACE / "pc/structured_memory"
sys.path.insert(0, str(SM))
import p0_smr_trace as p0  # noqa: E402
from build_model.window_bypass import apply_rotary_enc_prune  # noqa: E402

CONFIG_BUDGETS = {
    "E0": [256, 256, 256, 256], "U50": [128, 128, 128, 128],
    "D2": [160, 160, 160, 160], "D3": [256, 128, 128, 128],
    "D1": [192, 192, 192, 192], "D4": [256, 256, 128, 128],
}
FULL_NK = 9240
NUM_PTR = 28
Q_TOKENS = 4096
HISTORY_TOKENS = 1020
HISTORY_POSITIONS = np.arange(4096, 4096 + HISTORY_TOKENS, dtype=np.int64)
RECENT_POSITIONS = np.arange(24576, 28672, dtype=np.int64)
SEED = 20261205


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def selected_events(config: str) -> list[dict]:
    path = ROOT / f"results/raw/track_a/{config}/bike-packing/selection_events.json"
    if not path.is_file():
        import gzip
        with gzip.open(path.with_suffix(".json.gz"), "rt", encoding="utf-8") as handle:
            events = json.load(handle)
    else:
        events = json.loads(path.read_text(encoding="utf-8"))
    selected = [e for e in events if e.get("event") == "condition_select"
                and e.get("frame") == 7 and e.get("obj_idx") == 0]
    selected.sort(key=lambda e: e["layer"])
    if len(selected) != 4:
        raise RuntimeError(f"Expected four F7 object-0 events for {config}, got {len(selected)}")
    return selected


def block_ids(config: str, layer: int) -> np.ndarray:
    event = selected_events(config)[layer]
    ids = np.asarray(event.get("block_ids", range(256)), dtype=np.int64)
    if len(ids) != CONFIG_BUDGETS[config][layer] or len(np.unique(ids)) != len(ids):
        raise RuntimeError(f"Invalid block IDs for {config} L{layer}")
    return ids


def token_indices(config: str, layer: int) -> np.ndarray:
    blocks = block_ids(config, layer)
    condition = (blocks[:, None] * 16 + np.arange(16, dtype=np.int64)[None, :]).reshape(-1)
    tail = np.arange(4096, FULL_NK, dtype=np.int64)
    return np.concatenate([condition, tail])


def rope_positions(config: str, layer: int) -> np.ndarray:
    condition = token_indices(config, layer)[:CONFIG_BUDGETS[config][layer] * 16]
    positions = np.concatenate([condition, HISTORY_POSITIONS, RECENT_POSITIONS])
    expected = CONFIG_BUDGETS[config][layer] * 16 + HISTORY_TOKENS + Q_TOKENS
    assert len(positions) == expected == FULL_NK - (256 - CONFIG_BUDGETS[config][layer]) * 16 - NUM_PTR
    return positions


class FixedCrossAttention(nn.Module):
    def __init__(self, source, positions: np.ndarray):
        super().__init__()
        self.source = copy.deepcopy(source)
        self.num_ptr = NUM_PTR
        positions = torch.from_numpy(positions.copy())
        self.register_buffer("rope_positions", positions, persistent=False)

    def forward(self, tgt, memory, memory_pos, query_pos):
        mod = self.source
        tgt2 = mod.norm2(tgt)
        q = tgt2 + query_pos
        k = memory + memory_pos
        v = memory
        q_heads = mod.cross_attn_image._separate_heads(mod.cross_attn_image.q_proj(q), mod.cross_attn_image.num_heads)
        k_heads = mod.cross_attn_image._separate_heads(mod.cross_attn_image.k_proj(k), mod.cross_attn_image.num_heads)
        v_heads = mod.cross_attn_image._separate_heads(mod.cross_attn_image.v_proj(v), mod.cross_attn_image.num_heads)
        # This is the same real-valued rewrite used by the prior export toolchain.
        from sam2.modeling.position_encoding import init_t_xy
        dim = mod.cross_attn_image.internal_dim // mod.cross_attn_image.num_heads
        theta = mod.cross_attn_image.compute_cis.keywords.get("theta", 10000.0)
        freqs_x = 1.0 / (theta ** (torch.arange(0, dim, 4)[:dim // 4].float() / dim))
        freqs_y = 1.0 / (theta ** (torch.arange(0, dim, 4)[:dim // 4].float() / dim))
        tx, ty = init_t_xy(64, 64)
        angles = torch.cat([torch.outer(tx, freqs_x), torch.outer(ty, freqs_y)], dim=-1)
        cos, sin = torch.cos(angles), torch.sin(angles)
        total = 28672
        repeats = total // Q_TOKENS
        cos_all = cos.repeat(repeats, 1)[self.rope_positions]
        sin_all = sin.repeat(repeats, 1)[self.rope_positions]

        def rotate(x, c, s):
            xr = x.float().reshape(*x.shape[:-1], -1, 2)
            x0, x1 = xr[..., 0], xr[..., 1]
            return torch.stack([x0 * c - x1 * s, x0 * s + x1 * c], dim=-1).flatten(-2).type_as(x)

        q_heads = rotate(q_heads, cos, sin)
        nr = k_heads.shape[-2] - self.num_ptr
        k_rope = rotate(k_heads[:, :, :nr], cos_all, sin_all)
        k_heads = torch.cat([k_rope, k_heads[:, :, nr:]], dim=-2)
        scale = 1.0 / math.sqrt(q_heads.shape[-1])
        probabilities = torch.softmax(q_heads @ k_heads.transpose(-2, -1) * scale, dim=-1)
        attn = probabilities @ v_heads
        out = mod.cross_attn_image.out_proj(mod.cross_attn_image._recombine_heads(attn))
        return tgt + mod.dropout2(out)


def forward_self_attention(base, tgt, query_pos):
    """Real-valued equivalent of the layer self-attention for legacy ONNX export."""
    mod = base.self_attn
    tgt2 = base.norm1(tgt)
    q = k = tgt2 + query_pos if base.pos_enc_at_attn else tgt2
    q_heads = mod._separate_heads(mod.q_proj(q), mod.num_heads)
    k_heads = mod._separate_heads(mod.k_proj(k), mod.num_heads)
    v_heads = mod._separate_heads(mod.v_proj(tgt2), mod.num_heads)
    if hasattr(mod, "rope_k_repeat"):
        from sam2.modeling.position_encoding import init_t_xy
        dim = mod.internal_dim // mod.num_heads
        theta = mod.compute_cis.keywords.get("theta", 10000.0)
        freqs_x = 1.0 / (theta ** (torch.arange(0, dim, 4)[:dim // 4].float() / dim))
        freqs_y = 1.0 / (theta ** (torch.arange(0, dim, 4)[:dim // 4].float() / dim))
        tx, ty = init_t_xy(64, 64)
        angles = torch.cat([torch.outer(tx, freqs_x), torch.outer(ty, freqs_y)], dim=-1)
        cos, sin = torch.cos(angles), torch.sin(angles)
        def rotate(x):
            xr = x.float().reshape(*x.shape[:-1], -1, 2)
            x0, x1 = xr[..., 0], xr[..., 1]
            return torch.stack([x0 * cos - x1 * sin, x0 * sin + x1 * cos], dim=-1).flatten(-2).type_as(x)
        q_heads = rotate(q_heads)
        k_heads = rotate(k_heads)
    probabilities = torch.softmax(q_heads @ k_heads.transpose(-2, -1) / math.sqrt(q_heads.shape[-1]), dim=-1)
    out = mod.out_proj(mod._recombine_heads(probabilities @ v_heads))
    return tgt + base.dropout1(out)


class ReplayGraph(nn.Module):
    def __init__(self, ma, config: str, single: bool, prepared: bool):
        super().__init__()
        self.single = single
        self.prepared = prepared
        self.config = config
        self.layers = nn.ModuleList()
        self.register_buffer("query_positions", torch.arange(Q_TOKENS, dtype=torch.int64), persistent=False)
        for layer in range(1 if single else 4):
            cross = FixedCrossAttention(ma.layers[layer], rope_positions(config, layer))
            if single:
                self.layers.append(cross)
            else:
                holder = nn.Module()
                holder.layer = ma.layers[layer]
                holder.cross = cross
                self.layers.append(holder)
        if not single:
            self.norm = copy.deepcopy(ma.norm)
        for layer in range(1 if single else 4):
            indices = torch.from_numpy(token_indices(config, layer).copy())
            self.register_buffer(f"indices_{layer}", indices, persistent=False)

    def select_memory(self, memory, memory_pos, layer):
        if self.prepared:
            return memory, memory_pos
        indices = getattr(self, f"indices_{layer}")
        return memory.index_select(0, indices), memory_pos.index_select(0, indices)

    def forward(self, curr, curr_pos, *memories):
        if self.single:
            memory, memory_pos = self.select_memory(memories[0], memories[1], 0)
            # Sequence-first public inputs; batch-first internal layout.
            tgt = curr.transpose(0, 1)
            out = self.layers[0](tgt, memory.transpose(0, 1), memory_pos.transpose(0, 1), curr_pos.transpose(0, 1))
            return out.transpose(0, 1)
        output = curr + 0.1 * curr_pos
        output = output.transpose(0, 1)
        query_pos = curr_pos.transpose(0, 1)
        for layer in range(4):
            memory, memory_pos = self.select_memory(memories[2 * layer], memories[2 * layer + 1], layer)
            holder = self.layers[layer]
            base = holder.layer
            tgt = forward_self_attention(base, output, query_pos)
            tgt = holder.cross(tgt, memory.transpose(0, 1), memory_pos.transpose(0, 1), query_pos)
            tgt2 = base.norm3(tgt)
            tgt2 = base.linear2(base.dropout(base.activation(base.linear1(tgt2))))
            output = tgt + base.dropout3(tgt2)
        return self.norm(output).transpose(0, 1)


def export_case(predictor, case_id: str, config: str, single: bool, prepared: bool, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    graph = ReplayGraph(predictor.memory_attention, config, single, prepared).eval()
    memories = []
    input_names = ["curr", "curr_pos"]
    rng = np.random.default_rng(SEED)
    inputs = {
        "curr": (rng.standard_normal((Q_TOKENS, 1, 256)) * 0.1).astype(np.float32),
        "curr_pos": (rng.standard_normal((Q_TOKENS, 1, 256)) * 0.1).astype(np.float32),
    }
    args = [torch.from_numpy(inputs["curr"]), torch.from_numpy(inputs["curr_pos"])]
    for layer in range(1 if single else 4):
        nk = CONFIG_BUDGETS[config][layer] * 16 + HISTORY_TOKENS + Q_TOKENS + NUM_PTR
        source_nk = nk if prepared else FULL_NK
        for kind in ("memory", "memory_pos"):
            name = f"{kind}{layer}"
            arr = (rng.standard_normal((source_nk, 1, 64)) * 0.1).astype(np.float32)
            inputs[name] = arr
            input_names.append(name)
            args.append(torch.from_numpy(arr))
    onnx_path = out / "model.onnx"
    with torch.no_grad():
        reference = graph(*args).detach().cpu().numpy().astype(np.float32)
        torch.onnx.export(graph, tuple(args), str(onnx_path), input_names=input_names,
                          output_names=["output"], opset_version=17, dynamo=False,
                          do_constant_folding=False)
    reference.tofile(out / "ref_output_0.bin")
    for index, name in enumerate(input_names):
        inputs[name].tofile(out / f"input_{index}.bin")
    with (out / "case.txt").open("w", encoding="utf-8", newline="\n") as handle:
        for index, name in enumerate(input_names):
            shape = " ".join(map(str, inputs[name].shape))
            handle.write(f"tensor in_{name} float32 {inputs[name].ndim} {shape} input_{index}.bin\n")
        shape = " ".join(map(str, reference.shape))
        handle.write(f"tensor out_output float32 {reference.ndim} {shape} ref_output_0.bin\n")
    (out / "input_names.json").write_text(json.dumps(input_names, indent=2) + "\n", encoding="utf-8")
    return {
        "case_id": case_id, "config": config, "level": "single_cross_attention" if single else "serial_four_layer",
        "path": "prepared" if prepared else "gather_pack_projection", "source_sequence": "bike-packing",
        "source_frame": 7, "source_obj_idx": 0, "source_object_id": 1,
        "budgets": CONFIG_BUDGETS[config][:1] if single else CONFIG_BUDGETS[config],
        "nk": [CONFIG_BUDGETS[config][layer] * 16 + HISTORY_TOKENS + Q_TOKENS + NUM_PTR
               for layer in range(1 if single else 4)],
        "input_nk": [inputs[f"memory{layer}"].shape[0] for layer in range(1 if single else 4)],
        "block_ids_sha256": [sha256_bytes(block_ids(config, layer).astype(np.int64).tobytes())
                             for layer in range(1 if single else 4)],
        "token_indices_sha256": [sha256_bytes(token_indices(config, layer).astype(np.int64).tobytes())
                                 for layer in range(1 if single else 4)],
        "history_position_replay": "controlled: original positions 4096..5115; Track A persisted only history-mask hashes",
        "recent_position_replay": "original positions 24576..28671", "num_obj_ptr_tokens": NUM_PTR,
        "precision": "FP32", "tf32": False, "selector_cost_ms": 0,
        "output_shape": list(reference.shape), "output_sha256": sha256_bytes(reference.tobytes()),
        "onnx_bytes": onnx_path.stat().st_size,
        "onnx_sha256": sha256_bytes(onnx_path.read_bytes()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", default="single_E0_pre,single_U50_pre,single_U50_prep,full_E0_pre,full_U50_pre,full_U50_prep")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/track_b/models")
    args = parser.parse_args()
    specs = {}
    for config in CONFIG_BUDGETS:
        specs[f"full_{config}_pre"] = (config, False, True)
        if config != "E0":
            specs[f"full_{config}_prep"] = (config, False, False)
    for config in ("E0", "D1", "D2", "U50"):
        specs[f"single_{config}_pre"] = (config, True, True)
    specs["single_U50_prep"] = ("U50", True, False)
    requested = args.cases.split(",")
    unknown = set(requested) - set(specs)
    if unknown:
        raise SystemExit(f"Unknown cases: {sorted(unknown)}")
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    predictor = p0.build_predictor("topk").cpu().eval()
    records = []
    for case_id in requested:
        config, single, prepared = specs[case_id]
        print(f"EXPORT {case_id}", flush=True)
        record = export_case(predictor, case_id, config, single, prepared, args.output / case_id)
        records.append(record)
        manifest = args.output / "manifest.json"
        old = json.loads(manifest.read_text(encoding="utf-8")) if manifest.is_file() else []
        by_id = {row["case_id"]: row for row in old}
        by_id[case_id] = record
        manifest.write_text(json.dumps([by_id[key] for key in sorted(by_id)], indent=2) + "\n", encoding="utf-8")
        print(json.dumps(record, indent=2), flush=True)


if __name__ == "__main__":
    main()
