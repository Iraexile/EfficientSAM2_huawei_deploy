"""KVR-01 five-strategy continuous four-layer PC CPU Replay.

R0 implements U50-S64-P1 without cross-frame caching. R1-R4 only change
condition K/V materialization. Captured history masks are Replay inputs, not
reference-state writeback or a causal closed-loop claim.
"""
from __future__ import annotations

import argparse
import copy
import csv
import ctypes
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"
VARIANTS = ("R0", "R1", "R2", "R3", "R4")
ATOL = RTOL = 1e-4


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def process_memory() -> dict:
    """Process-level RSS/high-water sampling outside the timed model path."""
    if os.name == "nt":
        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
            ]
        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        ctypes.windll.kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        ctypes.windll.psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong,
        ]
        ctypes.windll.psapi.GetProcessMemoryInfo.restype = ctypes.c_int
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        if not ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            raise RuntimeError("GetProcessMemoryInfo failed")
        return {
            "process_rss_bytes": int(counters.WorkingSetSize),
            "process_peak_working_set_bytes": int(counters.PeakWorkingSetSize),
            "memory_source": "Windows GetProcessMemoryInfo",
        }
    import resource
    return {
        "process_rss_bytes": 0,
        "process_peak_working_set_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024,
        "memory_source": "resource.ru_maxrss; current RSS unavailable",
    }


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"No rows for {path}")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def rotate_real(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    pairs = x.float().reshape(*x.shape[:-1], -1, 2)
    x0, x1 = pairs[..., 0], pairs[..., 1]
    return torch.stack((x0 * cos - x1 * sin, x0 * sin + x1 * cos), dim=-1).flatten(-2).type_as(x)


def metrics(candidate: torch.Tensor, reference: torch.Tensor) -> dict:
    a = candidate.detach().float().cpu().contiguous().numpy()
    b = reference.detach().float().cpu().contiguous().numpy()
    if a.shape != b.shape:
        raise RuntimeError(f"Shape mismatch {a.shape} != {b.shape}")
    delta = np.abs(a.astype(np.float64) - b.astype(np.float64))
    tolerance = ATOL + RTOL * np.abs(b.astype(np.float64))
    denominator = np.linalg.norm(b.astype(np.float64).ravel())
    return {
        "shape": "x".join(map(str, a.shape)), "elements": int(a.size),
        "max_absolute_error": float(delta.max()) if delta.size else 0.0,
        "relative_l2": float(np.linalg.norm(delta.ravel()) / (denominator + 1e-30)),
        "violations": int(np.count_nonzero(delta > tolerance)),
        "nonfinite": int(np.count_nonzero(~np.isfinite(a))),
        "byte_equal": a.tobytes() == b.tobytes(),
        "pass": bool(np.count_nonzero(delta > tolerance) == 0 and np.isfinite(a).all()),
    }


class ConditionBank:
    def __init__(self, key: dict, allocate_v: bool, eager_v: bool):
        self.key = dict(key)
        self.k_post_rope = None
        self.v_projected = None
        self.v_valid = None
        self.valid = True
        self.k_builds = 0
        self.v_eager_builds = 0
        self.allocate_v = allocate_v
        self.eager_v = eager_v
        if allocate_v:
            # Token-major full-capacity V storage. R4 fills only selected tokens,
            # but reserves the same 4096-token capacity as the eager variants.
            self.v_projected = torch.empty((1, 1, 4096, 256), dtype=torch.float32)
            if not eager_v:
                self.v_valid = torch.zeros(4096, dtype=torch.bool)

    def validate(self, key: dict) -> None:
        if not self.valid or key != self.key:
            raise RuntimeError("ConditionBank invalidation/key mismatch")

    def allocated_bytes(self) -> int:
        total = 0
        if self.k_post_rope is not None:
            total += self.k_post_rope.numel() * self.k_post_rope.element_size()
        if self.v_projected is not None:
            total += self.v_projected.numel() * self.v_projected.element_size()
        if self.v_valid is not None:
            total += self.v_valid.numel() * self.v_valid.element_size()
        return total


class FiveStrategyReplay:
    def __init__(self, predictor, attention_mass_scores, select_block_ids, indices_from_blocks,
                 block_tokens, query_indices, compute_axial_cis):
        self.ma = predictor.memory_attention.eval()
        self.attention_mass_scores = attention_mass_scores
        self.select_block_ids = select_block_ids
        self.indices_from_blocks = indices_from_blocks
        self.block_tokens = torch.from_numpy(block_tokens.copy())
        self.query_indices = torch.from_numpy(query_indices.copy())
        cross = self.ma.layers[0].cross_attn_image
        dim = cross.internal_dim // cross.num_heads
        freqs = compute_axial_cis(dim=dim, end_x=64, end_y=64, theta=10000.0)
        angles = torch.view_as_real(freqs)
        self.query_cos = angles[..., 0].contiguous()
        self.query_sin = angles[..., 1].contiguous()
        self.all_cos = self.query_cos.repeat(7, 1)
        self.all_sin = self.query_sin.repeat(7, 1)
        self_module = self.ma.layers[0].self_attn
        self_dim = self_module.internal_dim // self_module.num_heads
        self_freqs = compute_axial_cis(dim=self_dim, end_x=64, end_y=64, theta=10000.0)
        self_angles = torch.view_as_real(self_freqs)
        self.self_cos = self_angles[..., 0].contiguous()
        self.self_sin = self_angles[..., 1].contiguous()
        self.weight_hashes = {}
        for layer, base in enumerate(self.ma.layers):
            for kind in ("k", "v"):
                module = getattr(base.cross_attn_image, f"{kind}_proj")
                digest = hashlib.sha256()
                digest.update(module.weight.detach().cpu().contiguous().numpy().tobytes())
                digest.update(module.bias.detach().cpu().contiguous().numpy().tobytes())
                self.weight_hashes[(layer, kind)] = digest.hexdigest()

    def self_attention(self, base, tgt, query_pos):
        module = base.self_attn
        tgt2 = base.norm1(tgt)
        q = k = tgt2 + query_pos if base.pos_enc_at_attn else tgt2
        q_heads = module._separate_heads(module.q_proj(q), module.num_heads)
        k_heads = module._separate_heads(module.k_proj(k), module.num_heads)
        v_heads = module._separate_heads(module.v_proj(tgt2), module.num_heads)
        q_heads = rotate_real(q_heads, self.self_cos, self.self_sin)
        k_heads = rotate_real(k_heads, self.self_cos, self.self_sin)
        probabilities = torch.softmax(q_heads @ k_heads.transpose(-2, -1) / math.sqrt(q_heads.shape[-1]), dim=-1)
        return tgt + base.dropout1(module.out_proj(module._recombine_heads(probabilities @ v_heads)))

    def key(self, layer: int, condition_version: str) -> dict:
        return {
            "object": 1, "layer": layer, "condition_version": condition_version,
            "k_weight": self.weight_hashes[(layer, "k")],
            "v_weight": self.weight_hashes[(layer, "v")],
            "rope": "original-token-ids/axial-cis-v1",
            "dtype": "float32", "layout": "token-major/[1,1,4096,256]", "generation": 1,
        }

    @torch.inference_mode()
    def initialize(self, strategy: str, condition_memory: torch.Tensor,
                   condition_pos: torch.Tensor, condition_version: str) -> list[ConditionBank | None]:
        # Capture uses [tokens, batch, channels]; projections require
        # [batch, tokens, channels], matching the online cross-attention path.
        condition_memory = condition_memory.transpose(0, 1)
        condition_pos = condition_pos.transpose(0, 1)
        banks = []
        for layer, base in enumerate(self.ma.layers):
            if strategy == "R0":
                banks.append(None)
                continue
            bank_key = self.key(layer, condition_version)
            bank = ConditionBank(bank_key, allocate_v=strategy in ("R2", "R3", "R4"), eager_v=strategy in ("R2", "R3"))
            module = base.cross_attn_image
            condition_k = condition_memory + condition_pos
            if strategy in ("R1", "R3", "R4"):
                projected = module._separate_heads(module.k_proj(condition_k), module.num_heads)
                bank.k_post_rope = rotate_real(projected, self.all_cos[:4096], self.all_sin[:4096]).contiguous()
                bank.k_builds += 1
            if strategy in ("R2", "R3"):
                bank.v_projected = module._separate_heads(module.v_proj(condition_memory), module.num_heads).contiguous()
                bank.v_eager_builds += 1
            banks.append(bank)
        return banks

    def project_rope(self, module, value: torch.Tensor, positions: torch.Tensor, num_excl: int) -> torch.Tensor:
        projected = module._separate_heads(module.k_proj(value), module.num_heads)
        rope_count = projected.shape[2] - num_excl
        cos = self.all_cos.index_select(0, positions)
        sin = self.all_sin.index_select(0, positions)
        rotated = rotate_real(projected[:, :, :rope_count], cos, sin)
        if num_excl:
            return torch.cat((rotated, projected[:, :, rope_count:]), dim=2)
        return rotated

    def cross_attention(self, base, layer: int, tgt: torch.Tensor, frame: dict,
                        strategy: str, banks: list, diagnostic: bool, fixed_ids):
        cross_started = time.perf_counter()
        module = base.cross_attn_image
        memory, memory_pos = frame["memory"], frame["memory_pos"]
        history = frame["history"][layer]
        # Captured memory is [tokens, batch, channels] before transposition.
        num_excl = int(memory.shape[0] - 28672)
        memory = memory.transpose(0, 1)
        memory_pos = memory_pos.transpose(0, 1)
        query_pos = frame["curr_pos"].transpose(0, 1)
        tgt2 = base.norm2(tgt)
        q = tgt2 + query_pos if base.pos_enc_at_cross_attn_queries else tgt2
        q_projected = module._separate_heads(module.q_proj(q), module.num_heads)
        q_score = rotate_real(q_projected, self.query_cos, self.query_sin)
        k = memory + memory_pos if base.pos_enc_at_cross_attn_keys else memory
        v = memory
        condition_k, condition_v = k[:, :4096], v[:, :4096]
        dynamic_k = torch.cat((k[:, 4096:24576][:, history], k[:, 24576:]), dim=1)
        dynamic_v = torch.cat((v[:, 4096:24576][:, history], v[:, 24576:]), dim=1)
        history_ids = 4096 + torch.nonzero(history, as_tuple=False).flatten()
        tail_ids = torch.arange(24576, 28672, dtype=torch.int64)
        dynamic_positions = torch.cat((history_ids, tail_ids))
        bank = banks[layer]
        condition_k_tokens = 0
        condition_v_miss_tokens = 0
        if strategy in ("R0", "R2"):
            full_k = torch.cat((condition_k, dynamic_k), dim=1)
            full_positions = torch.cat((torch.arange(4096), dynamic_positions))
            k_score = self.project_rope(module, full_k, full_positions, num_excl)
            condition_k_tokens = 4096
        else:
            bank.validate(self.key(layer, frame["condition_version"]))
            dynamic_post = self.project_rope(module, dynamic_k, dynamic_positions, num_excl)
            k_score = torch.cat((bank.k_post_rope, dynamic_post), dim=2)
        if fixed_ids is None:
            score_result = self.attention_mass_scores(q_score, k_score, method="S64")
            block_scores = score_result.block_scores
            block_ids = self.select_block_ids(block_scores, 128)
        else:
            block_scores = None
            block_ids = np.asarray(fixed_ids[layer], dtype=np.int64)
        token_np = self.indices_from_blocks(block_ids)
        token_ids = torch.from_numpy(token_np)
        condition_compact_k = k_score[:, :, :4096].index_select(2, token_ids)
        k_main = torch.cat((condition_compact_k, k_score[:, :, 4096:]), dim=2).contiguous()
        if strategy in ("R0", "R1"):
            condition_compact_v = module._separate_heads(
                module.v_proj(condition_v.index_select(1, token_ids)), module.num_heads)
            dynamic_projected_v = module._separate_heads(module.v_proj(dynamic_v), module.num_heads)
            v_main = torch.cat((condition_compact_v, dynamic_projected_v), dim=2).contiguous()
            union_tokens = 0
        elif strategy in ("R2", "R3"):
            bank.validate(self.key(layer, frame["condition_version"]))
            condition_compact_v = bank.v_projected.index_select(2, token_ids)
            dynamic_projected_v = module._separate_heads(module.v_proj(dynamic_v), module.num_heads)
            v_main = torch.cat((condition_compact_v, dynamic_projected_v), dim=2).contiguous()
            union_tokens = 4096
        else:
            bank.validate(self.key(layer, frame["condition_version"]))
            missing = ~bank.v_valid[token_ids]
            missing_ids = token_ids[missing]
            condition_v_miss_tokens = int(missing_ids.numel())
            if condition_v_miss_tokens:
                miss_values = module._separate_heads(module.v_proj(condition_v.index_select(1, missing_ids)), module.num_heads)
                bank.v_projected.index_copy_(2, missing_ids, miss_values)
                bank.v_valid[missing_ids] = True
            condition_compact_v = bank.v_projected.index_select(2, token_ids)
            dynamic_projected_v = module._separate_heads(module.v_proj(dynamic_v), module.num_heads)
            v_main = torch.cat((condition_compact_v, dynamic_projected_v), dim=2).contiguous()
            union_tokens = int(bank.v_valid.sum())
        prepare_ms = (time.perf_counter() - cross_started) * 1000.0
        scores = q_score @ k_main.transpose(-2, -1) / math.sqrt(256)
        probabilities = torch.softmax(scores, dim=-1)
        attention = probabilities @ v_main
        out = module.out_proj(module._recombine_heads(attention))
        rope_count = scores.shape[-1] - num_excl
        recent_start = rope_count - 4096
        recent = (scores[0, 0, :, recent_start:rope_count], v_main[:, :, recent_start:rope_count])
        detail = {
            "layer": layer, "block_ids": block_ids, "token_ids": token_np,
            "condition_k_projection_tokens": condition_k_tokens,
            "condition_v_miss_tokens": condition_v_miss_tokens,
            "condition_union_tokens": union_tokens,
            "cache_allocated_bytes": 0 if bank is None else bank.allocated_bytes(),
            "cache_effective_payload_bytes": ((0 if bank is None or bank.k_post_rope is None else bank.k_post_rope.numel() * 4)
                                               + union_tokens * 256 * 4),
            "selector_kv_prepare_ms": prepare_ms,
            "cross_attention_ms": (time.perf_counter() - cross_started) * 1000.0,
            "full_k_logical_bytes": k_score.numel() * k_score.element_size(),
            "compact_kv_logical_bytes": (k_main.numel() + v_main.numel()) * k_main.element_size(),
            "attention_scores_logical_bytes": scores.numel() * scores.element_size(),
            "history_sha256": sha(history.numpy().astype(np.bool_).tobytes()),
        }
        if diagnostic:
            sampled_q = q_score.index_select(2, self.query_indices)
            selector_scores = sampled_q @ k_score.transpose(-2, -1) / math.sqrt(256)
            # Stable log-domain Softmax normalizer; summing Softmax outputs would
            # be identically one and would not test the complete-K denominator.
            log_denominator = torch.logsumexp(selector_scores, dim=-1)
            detail.update({
                "condition_k": k_score[:, :, :4096], "block_scores": block_scores,
                "s64_scores": selector_scores, "softmax_log_denominator": log_denominator,
                "selected_condition_v": condition_compact_v,
                "compact_k": k_main, "compact_v": v_main,
                "cross_output": out, "recent_scores": recent[0], "recent_v": recent[1],
                "topk_boundary_gap": None if block_scores is None else torch.sort(block_scores, descending=True).values[127] - torch.sort(block_scores, descending=True).values[128],
            })
        return out, recent, detail

    @torch.inference_mode()
    def forward(self, frame: dict, strategy: str, banks: list, diagnostic=False, fixed_ids=None):
        curr, curr_pos = frame["curr"], frame["curr_pos"]
        output = curr + 0.1 * curr_pos if self.ma.pos_enc_at_input else curr
        output = output.transpose(0, 1)
        query_pos = curr_pos.transpose(0, 1)
        details = []
        for layer, base in enumerate(self.ma.layers):
            tgt = self.self_attention(base, output, query_pos)
            ca, recent, detail = self.cross_attention(base, layer, tgt, frame, strategy, banks, diagnostic, fixed_ids)
            tgt = tgt + base.dropout2(ca)
            tgt2 = base.norm3(tgt)
            tgt2 = base.linear2(base.dropout(base.activation(base.linear1(tgt2))))
            output = tgt + base.dropout3(tgt2)
            details.append(detail)
        return self.ma.norm(output).transpose(0, 1), details


class Runner:
    def __init__(self, args):
        self.args = args
        workspace = args.source_workspace.resolve()
        practical = workspace / "pc/structured_memory/v3_practical_u50"
        for path in (workspace, practical / "src", practical.parent, workspace / "pc/vendor/Efficient-SAM2"):
            sys.path.insert(0, str(path))
        import davis_runtime as dr
        from sampled_o1 import attention_mass_scores, select_block_ids, QUERY_INDICES
        from v3_layer_sensitivity.src.block_selection import BLOCK_TOKENS, indices_from_blocks
        from sam2.modeling.position_encoding import compute_axial_cis
        torch.set_num_threads(4)
        torch.set_num_interop_threads(1)
        torch.set_float32_matmul_precision("highest")
        predictor = dr.p0.build_sam2_video_predictor(dr.p0.CONFIG_YAML, dr.p0.CKPT, device="cpu")
        self.replay = FiveStrategyReplay(predictor, attention_mass_scores, select_block_ids,
                                         indices_from_blocks, BLOCK_TOKENS, QUERY_INDICES["S64"], compute_axial_cis)
        self.environment = {
            "python": sys.version, "torch": torch.__version__, "platform": platform.platform(),
            "processor": platform.processor(), "torch_threads": 4, "interop_threads": 1,
            "float32_matmul_precision": "highest", "mkldnn": torch.backends.mkldnn.is_available(),
            "cuda_used_for_replay_or_performance": False,
        }

    def load_frame(self, sequence: str, frame: int) -> dict:
        folder = ROOT / "artifacts" / sequence / f"F{frame:02d}"
        memory = torch.from_numpy(np.load(folder / "memory.npy", allow_pickle=False))
        memory_pos = torch.from_numpy(np.load(folder / "memory_pos.npy", allow_pickle=False))
        condition_version = sha(memory[:4096].numpy().tobytes() + memory_pos[:4096].numpy().tobytes())
        return {
            "curr": torch.from_numpy(np.load(folder / "curr.npy", allow_pickle=False)),
            "curr_pos": torch.from_numpy(np.load(folder / "curr_pos.npy", allow_pickle=False)),
            "memory": memory, "memory_pos": memory_pos,
            "history": [torch.from_numpy(np.load(folder / f"history_mask{layer}.npy", allow_pickle=False).astype(np.bool_)) for layer in range(4)],
            "condition_version": condition_version,
        }

    def validate_capture(self, sequence: str) -> None:
        versions = []
        for frame in range(7, 18):
            folder = ROOT / "artifacts" / sequence / f"F{frame:02d}"
            required = ["curr.npy", "curr_pos.npy", "memory.npy", "memory_pos.npy", "reference_ma_output.npy", *(f"history_mask{layer}.npy" for layer in range(4))]
            assert all((folder / name).is_file() for name in required), (sequence, frame)
            memory = np.load(folder / "memory.npy", mmap_mode="r", allow_pickle=False)
            memory_pos = np.load(folder / "memory_pos.npy", mmap_mode="r", allow_pickle=False)
            versions.append(sha(np.ascontiguousarray(memory[:4096]).tobytes() + np.ascontiguousarray(memory_pos[:4096]).tobytes()))
        assert len(set(versions)) == 1, f"Condition input changed within {sequence}"
        manifest_path = ROOT / "artifacts" / sequence / "capture_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert manifest["status"] == "PASS" and manifest["event_count"] == 44
        write_json(OUT / f"{sequence}_capture_validation.json", {
            "status": "PASS", "sequence": sequence, "effective_replay_frames": list(range(7, 18)),
            "condition_version": versions[0], "condition_inputs_byte_equal_across_frames": True,
            "f00_raw_ma_input_available": False,
            "condition_source": "F7 effective F0-derived condition region; original causal capture reports condition bank unmodified",
            "original_capture_manifest_sha256": sha(manifest_path.read_bytes()),
            "original_manifest_frames_list_includes_empty_f00_directory": True,
            "raw_assets_published": False,
        })

    def validate_invalidation(self, sequence: str) -> None:
        first = self.load_frame(sequence, 7)
        banks = self.replay.initialize("R4", first["memory"][:4096], first["memory_pos"][:4096], first["condition_version"])
        bank = banks[0]
        baseline = self.replay.key(0, first["condition_version"])
        rows = []
        mutations = {
            "object": 2, "layer": 1, "condition_version": "changed-condition",
            "k_weight": "changed-k-weight", "v_weight": "changed-v-weight",
            "rope": "changed-rope", "dtype": "float16", "layout": "changed-layout", "generation": 2,
        }
        for field, value in mutations.items():
            candidate = copy.deepcopy(baseline)
            candidate[field] = value
            try:
                bank.validate(candidate)
                rejected = False
            except RuntimeError:
                rejected = True
            rows.append({"field": field, "rejected": rejected, "pass": rejected})
        later = self.load_frame(sequence, 8)
        dynamic_tail_safe = later["condition_version"] == first["condition_version"]
        try:
            bank.validate(self.replay.key(0, later["condition_version"]))
            dynamic_tail_accepted = True
        except RuntimeError:
            dynamic_tail_accepted = False
        rows.append({"field": "dynamic_tail_only_update", "rejected": False,
                     "pass": dynamic_tail_safe and dynamic_tail_accepted})
        bank.valid = False
        try:
            bank.validate(baseline)
            invalid_state_rejected = False
        except RuntimeError:
            invalid_state_rejected = True
        rows.append({"field": "explicit_invalid_state", "rejected": invalid_state_rejected,
                     "pass": invalid_state_rejected})
        write_json(OUT / f"{sequence}_invalidation_tests.json", {
            "schema": "kvr01-cache-invalidation/v1", "sequence": sequence,
            "status": "PASS" if all(row["pass"] for row in rows) else "FAIL", "tests": rows,
            "condition_key_includes_both_k_and_v_weights": True,
            "dynamic_tail_does_not_change_condition_version": dynamic_tail_safe,
        })

    def numerical(self, sequence: str, frames: list[int]) -> None:
        events = json.loads((ROOT / "artifacts" / sequence / "selection_events.json").read_text(encoding="utf-8"))
        event_map = {(event["frame"], event["layer"]): event for event in events}
        banks = {}
        first = self.load_frame(sequence, frames[0])
        for variant in VARIANTS:
            banks[variant] = self.replay.initialize(variant, first["memory"][:4096], first["memory_pos"][:4096], first["condition_version"])
        metric_rows, id_rows, cache_rows, capture_rows = [], [], [], []
        for frame_id in frames:
            frame = self.load_frame(sequence, frame_id)
            output, reference = self.replay.forward(frame, "R0", banks["R0"], diagnostic=True)
            reference_final = output
            fixed_ids = {layer: reference[layer]["block_ids"] for layer in range(4)}
            for layer in range(4):
                event = event_map[(frame_id, layer)]
                actual_ids = event["block_ids"]
                replay_ids = reference[layer]["block_ids"].tolist()
                intersection = len(set(actual_ids) & set(replay_ids))
                union = len(set(actual_ids) | set(replay_ids))
                id_rows.append({"sequence": sequence, "frame": frame_id, "layer": layer, "variant": "CPU-R0-vs-captured-P1",
                                "exact": actual_ids == replay_ids, "recall": intersection / 128, "jaccard": intersection / union,
                                "boundary_gap": float(reference[layer]["topk_boundary_gap"])})
                folder = ROOT / "artifacts" / sequence / f"F{frame_id:02d}"
                for metric, candidate, captured in (
                    ("block_scores", reference[layer]["block_scores"], torch.from_numpy(np.load(folder / f"block_scores_l{layer}.npy"))),
                    ("cross_output", reference[layer]["cross_output"], torch.from_numpy(np.load(folder / f"reference_cross_output_l{layer}.npy"))),
                ):
                    capture_rows.append({"sequence": sequence, "frame": frame_id, "layer": layer, "metric": metric,
                                         **metrics(candidate, captured)})
                if layer == 3:
                    captured = torch.from_numpy(np.load(folder / "reference_ma_output.npy"))
                    capture_rows.append({"sequence": sequence, "frame": frame_id, "layer": 4, "metric": "final_ma_output",
                                         **metrics(reference_final, captured)})
            for variant in VARIANTS[1:]:
                output, details = self.replay.forward(frame, variant, banks[variant], diagnostic=True)
                for layer in range(4):
                    candidate, ref = details[layer], reference[layer]
                    for metric in ("condition_k", "block_scores", "s64_scores", "softmax_log_denominator",
                                   "selected_condition_v", "compact_k", "compact_v", "cross_output",
                                   "recent_scores", "recent_v"):
                        metric_rows.append({"sequence": sequence, "frame": frame_id, "layer": layer, "variant": variant,
                                            "test": "dynamic-selector", "metric": metric, **metrics(candidate[metric], ref[metric])})
                    actual_ids, replay_ids = candidate["block_ids"].tolist(), ref["block_ids"].tolist()
                    intersection = len(set(actual_ids) & set(replay_ids))
                    union = len(set(actual_ids) | set(replay_ids))
                    id_rows.append({"sequence": sequence, "frame": frame_id, "layer": layer, "variant": variant,
                                    "exact": actual_ids == replay_ids, "recall": intersection / 128, "jaccard": intersection / union,
                                    "boundary_gap": float(candidate["topk_boundary_gap"])})
                    cache_rows.append({"sequence": sequence, "frame": frame_id, "layer": layer, "variant": variant,
                                       "condition_k_projection_tokens": candidate["condition_k_projection_tokens"],
                                       "condition_v_miss_tokens": candidate["condition_v_miss_tokens"],
                                       "condition_union_tokens": candidate["condition_union_tokens"],
                                       "cache_allocated_bytes": candidate["cache_allocated_bytes"],
                                       "history_sha256": candidate["history_sha256"]})
                metric_rows.append({"sequence": sequence, "frame": frame_id, "layer": 4, "variant": variant,
                                    "test": "dynamic-selector", "metric": "final_ma_output", **metrics(output, reference_final)})
            if frame_id == frames[0]:
                for variant in VARIANTS[1:]:
                    output, details = self.replay.forward(frame, variant, banks[variant], diagnostic=True, fixed_ids=fixed_ids)
                    for layer in range(4):
                        for metric in ("condition_k", "selected_condition_v", "compact_k", "compact_v",
                                       "cross_output", "recent_scores", "recent_v"):
                            metric_rows.append({"sequence": sequence, "frame": frame_id, "layer": layer, "variant": variant,
                                                "test": "fixed-R0-ids-operator", "metric": metric,
                                                **metrics(details[layer][metric], reference[layer][metric])})
            print(f"NUMERICAL {sequence} F{frame_id} complete", flush=True)
            del reference, reference_final
            gc.collect()
        prefix = OUT / sequence
        write_csv(prefix.with_suffix(".numerical_metrics.csv"), metric_rows)
        write_csv(prefix.with_suffix(".id_diagnostics.csv"), id_rows)
        write_csv(prefix.with_suffix(".cache_events.csv"), cache_rows)
        write_csv(prefix.with_suffix(".capture_vs_cpu_r0.csv"), capture_rows)
        metrics_pass = all(row["pass"] for row in metric_rows)
        ids_exact = all(row["exact"] for row in id_rows if row["variant"] in VARIANTS[1:])
        write_json(prefix.with_suffix(".numerical_summary.json"), {
            "schema": "kvr01-numerical-summary/v1", "sequence": sequence, "frames": frames,
            "status": "PASS" if metrics_pass and ids_exact else "FAIL",
            "variant_metric_checks": len(metric_rows),
            "all_variant_metrics_within_existing_tolerance": metrics_pass,
            "all_variant_ids_exact": ids_exact,
            "captured_p1_cpu_r0_metrics_within_tolerance": all(row["pass"] for row in capture_rows),
            "captured_p1_cpu_r0_ids_exact": sum(row["exact"] for row in id_rows if row["variant"] == "CPU-R0-vs-captured-P1"),
            "captured_p1_id_comparisons": sum(row["variant"] == "CPU-R0-vs-captured-P1" for row in id_rows),
            "atol": ATOL, "rtol": RTOL, "raw_tensors_published": False,
            "causal_quality_or_closed_loop_claim": False,
        })

    def performance(self, sequence: str, rounds: int) -> None:
        rows = []
        first = self.load_frame(sequence, 7)
        for variant in VARIANTS:
            banks = self.replay.initialize(variant, first["memory"][:4096], first["memory_pos"][:4096], first["condition_version"])
            output, _ = self.replay.forward(first, variant, banks, diagnostic=False)
            float(output[0, 0, 0])
            del banks, output
        for round_id in range(rounds):
            order = VARIANTS if round_id % 2 == 0 else tuple(reversed(VARIANTS))
            for order_index, variant in enumerate(order):
                started = time.perf_counter()
                banks = self.replay.initialize(variant, first["memory"][:4096], first["memory_pos"][:4096], first["condition_version"])
                init_ms = (time.perf_counter() - started) * 1000.0
                cumulative = init_ms
                for frame_id in range(7, 18):
                    frame = self.load_frame(sequence, frame_id)
                    started = time.perf_counter()
                    output, details = self.replay.forward(frame, variant, banks, diagnostic=False)
                    elapsed = (time.perf_counter() - started) * 1000.0
                    observed = float(output[0, 0, 0])
                    cumulative += elapsed
                    memory = process_memory()
                    rows.append({
                        "sequence": sequence, "round": round_id, "order_index": order_index, "variant": variant,
                        "frame": frame_id, "online_N": frame_id - 6, "init_ms": init_ms,
                        "frame_ms": elapsed, "cumulative_ms": cumulative, "output_observed": observed,
                        "condition_k_projection_tokens": sum(detail["condition_k_projection_tokens"] for detail in details),
                        "condition_v_miss_tokens": sum(detail["condition_v_miss_tokens"] for detail in details),
                        "condition_union_tokens": sum(detail["condition_union_tokens"] for detail in details),
                        "cache_allocated_bytes": sum(detail["cache_allocated_bytes"] for detail in details),
                        "cache_effective_payload_bytes": sum(detail["cache_effective_payload_bytes"] for detail in details),
                        "selector_kv_prepare_ms": sum(detail["selector_kv_prepare_ms"] for detail in details),
                        "cross_attention_ms": sum(detail["cross_attention_ms"] for detail in details),
                        "full_k_logical_bytes": sum(detail["full_k_logical_bytes"] for detail in details),
                        "compact_kv_logical_bytes": sum(detail["compact_kv_logical_bytes"] for detail in details),
                        "attention_scores_logical_bytes": sum(detail["attention_scores_logical_bytes"] for detail in details),
                        **memory,
                        "measurement_boundary": "four-layer serial Self-Attention + dynamic S64 Selector + compact Cross-Attention + FFN + recent; no image/mask/memory encoder or E2E",
                    })
                    del output, details
                print(f"PERF {sequence} round={round_id} variant={variant} cumulative_ms={cumulative:.3f}", flush=True)
                write_csv(OUT / f"{sequence}_performance_raw.csv", rows)
                del banks
                gc.collect()
        write_json(OUT / f"{sequence}_performance_environment.json", self.environment)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-workspace", type=Path, required=True)
    parser.add_argument("--sequence", choices=("bike-packing", "drift-straight", "both"), default="both")
    parser.add_argument("--mode", choices=("validate", "numerical", "performance"), required=True)
    parser.add_argument("--frames", type=int, nargs="+", default=list(range(7, 18)))
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    runner = Runner(args)
    sequences = ("bike-packing", "drift-straight") if args.sequence == "both" else (args.sequence,)
    for sequence in sequences:
        runner.validate_capture(sequence)
        if args.mode == "validate":
            runner.validate_invalidation(sequence)
        elif args.mode == "numerical":
            runner.numerical(sequence, args.frames)
        elif args.mode == "performance":
            if args.frames != list(range(7, 18)):
                raise ValueError("Formal performance requires complete F7-F17")
            runner.performance(sequence, args.rounds)


if __name__ == "__main__":
    main()
