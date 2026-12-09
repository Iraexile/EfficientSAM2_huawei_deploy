"""MA-PROF-01 fine-grained R0 instrumentation.

The uninstrumented reference is the preserved KVR-01 FiveStrategyReplay.  The
profiled implementation repeats the same operations with perf_counter boundaries;
it does not change selection, caching, numerical precision, or state semantics.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
TASK = HERE.parent
OUT = TASK / "results"
ATOL = RTOL = 1e-4


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"No rows for {path}")
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class ProfiledReplay:
    """Dynamically subclasses the preserved R0 implementation."""

    def __new__(cls, base, *args, **kwargs):
        class Implementation(base.FiveStrategyReplay):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.events = []
                self.recent_cache = []
                self._event = None

            def mark(self, name, started):
                self._event[name] = (time.perf_counter() - started) * 1000.0

            def self_attention(self, base_layer, tgt, query_pos):
                total = time.perf_counter()
                module = base_layer.self_attn
                t = time.perf_counter(); tgt2 = base_layer.norm1(tgt); self.mark("self.norm1", t)
                t = time.perf_counter(); q = k = tgt2 + query_pos if base_layer.pos_enc_at_attn else tgt2; self.mark("self.pos_add", t)
                t = time.perf_counter(); q_heads = module._separate_heads(module.q_proj(q), module.num_heads); self.mark("self.q_projection", t)
                t = time.perf_counter(); k_heads = module._separate_heads(module.k_proj(k), module.num_heads); self.mark("self.k_projection", t)
                t = time.perf_counter(); v_heads = module._separate_heads(module.v_proj(tgt2), module.num_heads); self.mark("self.v_projection", t)
                t = time.perf_counter(); q_heads = base.rotate_real(q_heads, self.self_cos, self.self_sin); self.mark("self.q_rope", t)
                t = time.perf_counter(); k_heads = base.rotate_real(k_heads, self.self_cos, self.self_sin); self.mark("self.k_rope", t)
                t = time.perf_counter(); scores = q_heads @ k_heads.transpose(-2, -1) / math.sqrt(q_heads.shape[-1]); self.mark("self.qk", t)
                t = time.perf_counter(); probabilities = torch.softmax(scores, dim=-1); self.mark("self.softmax", t)
                t = time.perf_counter(); attention = probabilities @ v_heads; self.mark("self.pv", t)
                t = time.perf_counter(); projected = module.out_proj(module._recombine_heads(attention)); self.mark("self.out_projection", t)
                t = time.perf_counter(); result = tgt + base_layer.dropout1(projected); self.mark("self.residual", t)
                self.mark("self.total", total)
                return result

            def cross_attention(self, base_layer, layer, tgt, frame, strategy, banks, diagnostic, fixed_ids):
                if strategy != "R0" or fixed_ids is not None:
                    raise ValueError("MA-PROF-01 instruments only online R0")
                total = time.perf_counter()
                module = base_layer.cross_attn_image
                t = time.perf_counter()
                memory, memory_pos = frame["memory"], frame["memory_pos"]
                history = frame["history"][layer]
                num_excl = int(memory.shape[0] - 28672)
                memory = memory.transpose(0, 1); memory_pos = memory_pos.transpose(0, 1)
                query_pos = frame["curr_pos"].transpose(0, 1)
                self.mark("prepare.input_transform", t)
                t = time.perf_counter(); tgt2 = base_layer.norm2(tgt); self.mark("prepare.norm2", t)
                t = time.perf_counter(); q = tgt2 + query_pos if base_layer.pos_enc_at_cross_attn_queries else tgt2; self.mark("prepare.q_pos_add", t)
                t = time.perf_counter(); q_projected = module._separate_heads(module.q_proj(q), module.num_heads); self.mark("prepare.q_projection", t)
                t = time.perf_counter(); q_score = base.rotate_real(q_projected, self.query_cos, self.query_sin); self.mark("prepare.q_rope", t)
                t = time.perf_counter()
                k = memory + memory_pos if base_layer.pos_enc_at_cross_attn_keys else memory
                v = memory
                condition_k, condition_v = k[:, :4096], v[:, :4096]
                dynamic_k = torch.cat((k[:, 4096:24576][:, history], k[:, 24576:]), dim=1)
                dynamic_v = torch.cat((v[:, 4096:24576][:, history], v[:, 24576:]), dim=1)
                self.mark("prepare.dynamic_gather", t)
                t = time.perf_counter()
                history_ids = 4096 + torch.nonzero(history, as_tuple=False).flatten()
                tail_ids = torch.arange(24576, 28672, dtype=torch.int64)
                dynamic_positions = torch.cat((history_ids, tail_ids))
                self.mark("prepare.dynamic_positions", t)
                t = time.perf_counter()
                full_k = torch.cat((condition_k, dynamic_k), dim=1)
                full_positions = torch.cat((torch.arange(4096), dynamic_positions))
                self.mark("prepare.full_k_concat", t)
                t = time.perf_counter(); projected = module._separate_heads(module.k_proj(full_k), module.num_heads); self.mark("prepare.k_projection", t)
                t = time.perf_counter()
                rope_count = projected.shape[2] - num_excl
                cos = self.all_cos.index_select(0, full_positions)
                sin = self.all_sin.index_select(0, full_positions)
                rotated = base.rotate_real(projected[:, :, :rope_count], cos, sin)
                k_score = torch.cat((rotated, projected[:, :, rope_count:]), dim=2) if num_excl else rotated
                self.mark("prepare.k_rope", t)
                t = time.perf_counter(); sampled_q = q_score.index_select(2, self.query_indices); self.mark("selector.q_sample", t)
                t = time.perf_counter(); selector_scores = torch.matmul(sampled_q, k_score.transpose(-2, -1)) * (1.0 / math.sqrt(256)); self.mark("selector.qk", t)
                t = time.perf_counter(); selector_probabilities = torch.softmax(selector_scores, dim=-1); self.mark("selector.softmax", t)
                t = time.perf_counter()
                token_mass_sum = torch.zeros(4096, dtype=torch.float64, device=q_score.device)
                condition_mass_parts = []
                for start in range(0, 64, 32):
                    end = min(start + 32, 64)
                    p_cond = selector_probabilities[0, 0, start:end, :4096]
                    token_mass_sum += p_cond.sum(dim=0).double()
                    condition_mass_parts.append(p_cond.sum(dim=1))
                token_mass = token_mass_sum / 64
                self.mark("selector.mass_reduction", t)
                t = time.perf_counter(); block_scores = token_mass[self.block_tokens].sum(dim=1).float(); self.mark("selector.block_score", t)
                t = time.perf_counter(); block_ids = self.select_block_ids(block_scores, 128); self.mark("selector.top128", t)
                t = time.perf_counter(); token_np = self.indices_from_blocks(block_ids); token_ids = torch.from_numpy(token_np); self.mark("selector.id_conversion", t)
                t = time.perf_counter(); condition_compact_k = k_score[:, :, :4096].index_select(2, token_ids); self.mark("prepare.condition_k_gather", t)
                t = time.perf_counter(); k_main = torch.cat((condition_compact_k, k_score[:, :, 4096:]), dim=2).contiguous(); self.mark("prepare.k_pack", t)
                t = time.perf_counter(); selected_condition_v = condition_v.index_select(1, token_ids); self.mark("prepare.condition_v_gather", t)
                t = time.perf_counter()
                condition_compact_v = module._separate_heads(module.v_proj(selected_condition_v), module.num_heads)
                dynamic_projected_v = module._separate_heads(module.v_proj(dynamic_v), module.num_heads)
                self.mark("prepare.v_projection", t)
                t = time.perf_counter(); v_main = torch.cat((condition_compact_v, dynamic_projected_v), dim=2).contiguous(); self.mark("prepare.v_pack", t)
                self.mark("prepare.total", total)
                formal = time.perf_counter()
                t = time.perf_counter(); scores = q_score @ k_main.transpose(-2, -1) / math.sqrt(256); self.mark("cross.qk", t)
                t = time.perf_counter(); probabilities = torch.softmax(scores, dim=-1); self.mark("cross.softmax", t)
                t = time.perf_counter(); attention = probabilities @ v_main; self.mark("cross.pv", t)
                t = time.perf_counter(); out = module.out_proj(module._recombine_heads(attention)); self.mark("cross.out_projection", t)
                t = time.perf_counter()
                score_rope_count = scores.shape[-1] - num_excl
                recent_start = score_rope_count - 4096
                recent = (scores[0, 0, :, recent_start:score_rope_count], v_main[:, :, recent_start:score_rope_count])
                self.mark("recent.raw_slice", t)
                self.mark("cross.formal_total", formal)
                self.mark("cross.total", total)
                detail = {
                    "layer": layer, "block_ids": block_ids, "token_ids": token_np,
                    "condition_k_projection_tokens": 4096, "condition_v_miss_tokens": 0,
                    "condition_union_tokens": 0, "cache_allocated_bytes": 0, "cache_effective_payload_bytes": 0,
                    "selector_kv_prepare_ms": self._event["prepare.total"],
                    "cross_attention_ms": self._event["cross.total"],
                    "full_k_logical_bytes": k_score.numel() * 4,
                    "compact_kv_logical_bytes": (k_main.numel() + v_main.numel()) * 4,
                    "attention_scores_logical_bytes": scores.numel() * 4,
                    "history_sha256": sha(history.numpy().astype(np.bool_).tobytes()),
                }
                if diagnostic:
                    log_denominator = torch.logsumexp(selector_scores, dim=-1)
                    detail.update({
                        "condition_k": k_score[:, :, :4096], "block_scores": block_scores,
                        "s64_scores": selector_scores, "softmax_log_denominator": log_denominator,
                        "selected_condition_v": condition_compact_v, "compact_k": k_main, "compact_v": v_main,
                        "cross_output": out, "recent_scores": recent[0], "recent_v": recent[1],
                        "topk_boundary_gap": torch.sort(block_scores, descending=True).values[127] - torch.sort(block_scores, descending=True).values[128],
                    })
                return out, recent, detail

            @torch.inference_mode()
            def forward(self, frame, strategy, banks, diagnostic=False, fixed_ids=None):
                if strategy != "R0":
                    raise ValueError("MA-PROF-01 instruments only R0")
                self.events = []; self.recent_cache = []
                total = time.perf_counter()
                t = time.perf_counter()
                curr, curr_pos = frame["curr"], frame["curr_pos"]
                output = curr + 0.1 * curr_pos if self.ma.pos_enc_at_input else curr
                output = output.transpose(0, 1); query_pos = curr_pos.transpose(0, 1)
                input_ms = (time.perf_counter() - t) * 1000.0
                details = []
                for layer, base_layer in enumerate(self.ma.layers):
                    layer_started = time.perf_counter(); self._event = {}
                    tgt = self.self_attention(base_layer, output, query_pos)
                    ca, recent, detail = self.cross_attention(base_layer, layer, tgt, frame, strategy, banks, diagnostic, fixed_ids)
                    ffn_started = time.perf_counter()
                    t = time.perf_counter(); tgt = tgt + base_layer.dropout2(ca); self.mark("ffn.cross_residual", t)
                    t = time.perf_counter(); tgt2 = base_layer.norm3(tgt); self.mark("ffn.norm3", t)
                    t = time.perf_counter(); hidden = base_layer.linear1(tgt2); self.mark("ffn.linear1", t)
                    t = time.perf_counter(); hidden = base_layer.dropout(base_layer.activation(hidden)); self.mark("ffn.activation_dropout", t)
                    t = time.perf_counter(); hidden = base_layer.linear2(hidden); self.mark("ffn.linear2", t)
                    t = time.perf_counter(); output = tgt + base_layer.dropout3(hidden); self.mark("ffn.residual", t)
                    self.mark("ffn.total", ffn_started)
                    self._event["layer_total"] = (time.perf_counter() - layer_started) * 1000.0
                    detail["profile_events"] = dict(self._event)
                    details.append(detail); self.events.append(dict(self._event)); self.recent_cache.append(recent)
                t = time.perf_counter(); result = self.ma.norm(output).transpose(0, 1); final_norm_ms = (time.perf_counter() - t) * 1000.0
                self.forward_meta = {"input_transform_ms": input_ms, "final_norm_ms": final_norm_ms,
                                     "forward_total_ms": (time.perf_counter() - total) * 1000.0}
                return result, details

        return Implementation(*args, **kwargs)


class Runner:
    def __init__(self, args):
        self.args = args
        spec = importlib.util.spec_from_file_location("ma_prof01_preserved_replay", HERE / "run_replay.py")
        self.base = importlib.util.module_from_spec(spec); spec.loader.exec_module(self.base)
        workspace = args.source_workspace.resolve()
        practical = workspace / "pc/structured_memory/v3_practical_u50"
        for path in (workspace, practical / "src", practical.parent, workspace / "pc/vendor/Efficient-SAM2"):
            sys.path.insert(0, str(path))
        import davis_runtime as dr
        from sampled_o1 import attention_mass_scores, select_block_ids, QUERY_INDICES
        from v3_layer_sensitivity.src.block_selection import BLOCK_TOKENS, indices_from_blocks
        from sam2.modeling.position_encoding import compute_axial_cis
        torch.set_num_threads(4); torch.set_num_interop_threads(1); torch.set_float32_matmul_precision("highest")
        predictor = dr.p0.build_sam2_video_predictor(dr.p0.CONFIG_YAML, dr.p0.CKPT, device="cpu")
        args_tuple = (predictor, attention_mass_scores, select_block_ids, indices_from_blocks, BLOCK_TOKENS, QUERY_INDICES["S64"], compute_axial_cis)
        self.plain = self.base.FiveStrategyReplay(*args_tuple)
        self.profiled = ProfiledReplay(self.base, *args_tuple)
        self.roots = {}
        for item in args.asset_root:
            sequence, path = item.split("=", 1); self.roots[sequence] = Path(path).resolve()
        self.environment = {
            "python": sys.version, "torch": torch.__version__, "platform": platform.platform(),
            "torch_threads": 4, "interop_threads": 1, "float32_matmul_precision": "highest",
            "mkldnn": torch.backends.mkldnn.is_available(), "cuda_used_for_replay_or_performance": False,
            "sequences": list(self.roots), "frames": list(range(7, 18)), "rounds": args.rounds,
            "source_model_workspace_sha256_not_applicable": "private local source; public code pins logical contracts only",
        }

    def load_frame(self, sequence, frame_id):
        folder = self.roots[sequence] / sequence / f"F{frame_id:02d}"
        memory = torch.from_numpy(np.load(folder / "memory.npy", allow_pickle=False))
        memory_pos = torch.from_numpy(np.load(folder / "memory_pos.npy", allow_pickle=False))
        return {
            "curr": torch.from_numpy(np.load(folder / "curr.npy", allow_pickle=False)),
            "curr_pos": torch.from_numpy(np.load(folder / "curr_pos.npy", allow_pickle=False)),
            "memory": memory, "memory_pos": memory_pos,
            "history": [torch.from_numpy(np.load(folder / f"history_mask{layer}.npy", allow_pickle=False).astype(np.bool_)) for layer in range(4)],
            "condition_version": sha(memory[:4096].numpy().tobytes() + memory_pos[:4096].numpy().tobytes()),
        }

    def numerical(self):
        sequence = "dog"; frame = self.load_frame(sequence, 7)
        expected, ref = self.plain.forward(frame, "R0", [None] * 4, diagnostic=True)
        actual, got = self.profiled.forward(frame, "R0", [None] * 4, diagnostic=True)
        rows = []
        for layer in range(4):
            ids_equal = ref[layer]["block_ids"].tolist() == got[layer]["block_ids"].tolist()
            rows.append({"sequence": sequence, "frame": 7, "layer": layer, "metric": "block_ids",
                         "pass": ids_equal, "byte_equal": ids_equal, "max_absolute_error": 0 if ids_equal else 1})
            for metric in ("block_scores", "compact_k", "compact_v", "cross_output", "recent_scores"):
                rows.append({"sequence": sequence, "frame": 7, "layer": layer, "metric": metric,
                             **self.base.metrics(got[layer][metric], ref[layer][metric])})
        rows.append({"sequence": sequence, "frame": 7, "layer": 4, "metric": "final_ma_output", **self.base.metrics(actual, expected)})
        captured = torch.from_numpy(np.load(self.roots[sequence] / sequence / "F07/reference_ma_output.npy", allow_pickle=False))
        rows.append({"sequence": sequence, "frame": 7, "layer": 4, "metric": "captured_reference_final_ma", **self.base.metrics(actual, captured)})
        write_csv(OUT / "correctness.csv", rows)
        status = all(row["pass"] for row in rows)
        write_json(OUT / "correctness_summary.json", {"status": "PASS" if status else "FAIL", "checks": len(rows),
            "all_ids_exact": all(r["pass"] for r in rows if r["metric"] == "block_ids"),
            "atol": ATOL, "rtol": RTOL, "raw_tensors_published": False, "causal_quality_claim": False})
        if not status:
            raise RuntimeError("Numerical precheck failed; formal performance prohibited")

    def recent_diagnostic(self, sequence, round_id, frame_id):
        rows = []
        for layer, (scores, values) in enumerate(self.profiled.recent_cache):
            del values
            total = time.perf_counter()
            t = time.perf_counter(); probabilities = torch.softmax(scores, dim=-1); softmax_ms = (time.perf_counter() - t) * 1000.0
            t = time.perf_counter(); mass = probabilities.mean(dim=0); mean_ms = (time.perf_counter() - t) * 1000.0
            t = time.perf_counter(); top = torch.topk(mass, 204); topk_ms = (time.perf_counter() - t) * 1000.0
            observed = float(top.indices[0]); total_ms = (time.perf_counter() - total) * 1000.0
            rows.append({"sequence": sequence, "round": round_id, "frame": frame_id, "layer": layer,
                         "recent.softmax": softmax_ms, "recent.query_mean": mean_ms, "recent.top204": topk_ms,
                         "recent.marginal_total": total_ms, "output_observed": observed})
        return rows

    def performance(self):
        frame_rows, event_rows, recent_rows = [], [], []
        first = {s: self.load_frame(s, 7) for s in self.roots}
        for sequence in self.roots:
            for replay in (self.plain, self.profiled):
                output, _ = replay.forward(first[sequence], "R0", [None] * 4, diagnostic=False); float(output[0, 0, 0]); del output
        for round_id in range(self.args.rounds):
            for sequence in self.roots:
                modes = ("plain", "profiled") if round_id % 2 == 0 else ("profiled", "plain")
                for order_index, mode in enumerate(modes):
                    replay = self.plain if mode == "plain" else self.profiled
                    for frame_id in range(7, 18):
                        frame = self.load_frame(sequence, frame_id)
                        started = time.perf_counter(); output, details = replay.forward(frame, "R0", [None] * 4, diagnostic=False)
                        elapsed = (time.perf_counter() - started) * 1000.0; observed = float(output[0, 0, 0])
                        memory = self.base.process_memory()
                        row = {"sequence": sequence, "round": round_id, "order_index": order_index, "mode": mode,
                               "frame": frame_id, "online_N": frame_id - 6, "frame_ms": elapsed, "output_observed": observed,
                               "forward_total_ms": getattr(replay, "forward_meta", {}).get("forward_total_ms", "") if mode == "profiled" else "",
                               "input_transform_ms": getattr(replay, "forward_meta", {}).get("input_transform_ms", "") if mode == "profiled" else "",
                               "final_norm_ms": getattr(replay, "forward_meta", {}).get("final_norm_ms", "") if mode == "profiled" else "",
                               **memory}
                        frame_rows.append(row)
                        if mode == "profiled":
                            for layer, detail in enumerate(details):
                                event_rows.append({"sequence": sequence, "round": round_id, "order_index": order_index,
                                                   "frame": frame_id, "layer": layer, **detail["profile_events"]})
                            recent_rows.extend(self.recent_diagnostic(sequence, round_id, frame_id))
                        del output, details, frame
                    write_csv(OUT / "frame_timings.csv", frame_rows)
                    if event_rows: write_csv(OUT / "layer_component_timings.csv", event_rows)
                    if recent_rows: write_csv(OUT / "recent_marginal_timings.csv", recent_rows)
                    gc.collect()
                    print(f"PERF round={round_id} sequence={sequence} mode={mode} complete", flush=True)
        write_json(OUT / "environment.json", self.environment)
        write_json(OUT / "execution_complete.json", {"status": "COMPLETE", "frame_rows": len(frame_rows),
            "component_rows": len(event_rows), "recent_rows": len(recent_rows), "all_runs_retained": True})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-workspace", type=Path, required=True)
    parser.add_argument("--asset-root", action="append", required=True, help="sequence=private artifact parent")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--mode", choices=("correctness", "performance"), required=True)
    args = parser.parse_args()
    if set(item.split("=", 1)[0] for item in args.asset_root) != {"dog", "bike-packing", "drift-straight"}:
        raise ValueError("Frozen matrix requires dog, bike-packing and drift-straight")
    runner = Runner(args)
    runner.numerical()
    if args.mode == "performance":
        runner.performance()


if __name__ == "__main__":
    main()
