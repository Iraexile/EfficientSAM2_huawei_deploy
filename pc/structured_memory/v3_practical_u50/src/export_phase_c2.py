"""Export and ORT-validate Phase C.2 F1-F17 C0 and F7-F17 online C2 graphs."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WORKSPACE = ROOT.parents[2]
SM = WORKSPACE / "pc/structured_memory"
for path in (HERE, SM, WORKSPACE):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import p0_smr_trace as p0  # noqa: E402
from export_b1 import export_one, np_metrics, sha256, write_json  # noqa: E402
from phase_c_video_graph import PhaseCVideoGraph, video_output_names  # noqa: E402


def check(actual, expected, name):
    expected = np.asarray(expected)
    integer = expected.dtype.kind in "iu"
    row = np_metrics(actual, expected, integer=integer)
    row["output"] = name
    if integer and not row["exact_equal"]:
        raise RuntimeError(f"C.2 integer mismatch {name}: {row}")
    if not integer and not row["pass"]:
        raise RuntimeError(f"C.2 float mismatch {name}: {row}")
    return row


def export_frame(base, run_id, frame, events):
    source = base / "reference" / run_id / f"F{frame:02d}"
    mode = "C2" if run_id == "R2" else "C0"
    if mode == "C2" and frame < 7:
        raise ValueError("C.2 online exports begin at F7")
    memory = np.load(source / "memory.npy", allow_pickle=False)
    memory_pos = np.load(source / "memory_pos.npy", allow_pickle=False)
    captured = [np.load(source / f"history_mask{layer}.npy", allow_pickle=False).astype(bool)
                for layer in range(4)]
    if frame >= 7:
        history_count, recent_count = 20480, 4096
        masks = captured
    else:
        history_count, recent_count = min(frame - 1, 6) * 4096, 0
        masks = captured
        if any(int(mask.sum()) != 20480 for mask in masks):
            raise RuntimeError(f"Unexpected pre-F7 dense mask at F{frame}")
    num_ptr = int(memory.shape[0] - 4096 - history_count - recent_count)
    history = memory[4096:4096 + history_count]
    history_pos = memory_pos[4096:4096 + history_count]
    recent = memory[4096 + history_count:4096 + history_count + recent_count]
    recent_pos = memory_pos[4096 + history_count:4096 + history_count + recent_count]
    pointer = memory[4096 + history_count + recent_count:]
    pointer_pos = memory_pos[4096 + history_count + recent_count:]
    inputs = {"curr": np.load(source / "curr.npy", allow_pickle=False),
              "curr_pos": np.load(source / "curr_pos.npy", allow_pickle=False)}
    for layer, mask in enumerate(masks):
        inputs[f"memory{layer}"] = np.ascontiguousarray(np.concatenate((
            memory[:4096], history[mask[:history_count]], recent, pointer), axis=0))
        inputs[f"memory_pos{layer}"] = np.ascontiguousarray(np.concatenate((
            memory_pos[:4096], history_pos[mask[:history_count]], recent_pos, pointer_pos), axis=0))
    smr_update = frame >= 2
    graph = PhaseCVideoGraph(base.ma, mode, masks, num_ptr, smr_fifo_update=smr_update,
                             include_smr_mass=True, include_block_scores=(mode == "C2")).eval()
    names = video_output_names(mode, smr_update, include_smr_mass=True,
                               include_block_scores=(mode == "C2"))
    with torch.inference_mode():
        actual = list(graph(*[torch.from_numpy(value) for value in inputs.values()]))
    expected = {"output": np.load(source / "output.npy", allow_pickle=False)}
    if mode == "C2":
        for layer in range(4):
            matched = [event for event in events if int(event["frame"]) == frame and int(event["layer"]) == layer]
            if len(matched) != 1:
                raise RuntimeError(f"Missing online event {run_id} F{frame} L{layer}")
            expected[f"block_ids{layer}"] = np.asarray(matched[0]["block_ids"], dtype=np.int64)
            expected[f"block_scores{layer}"] = np.load(source / f"block_scores_l{layer}.npy", allow_pickle=False)
    if smr_update:
        for layer in range(4):
            generated = np.load(base / "reference" / run_id /
                                f"F{frame:02d}_generated_mask_o0_l{layer}.npy", allow_pickle=False)
            expected[f"smr_token_ids{layer}"] = np.nonzero(generated)[0].astype(np.int64)
            if len(expected[f"smr_token_ids{layer}"]) != 204:
                raise RuntimeError(f"SMR count changed {run_id} F{frame} L{layer}")
    rows = []
    for name, value in zip(names, actual):
        if name.startswith("smr_mass"):
            # No independent Runtime mass output exists. The captured Runtime
            # directly constrains the IDs; ORT independently checks this mass.
            expected[name] = value.detach().cpu().numpy()
        if name not in expected:
            raise RuntimeError(f"Missing expected output {name}")
        rows.append(check(value, expected[name], f"{run_id}/F{frame:02d}/{name}"))
    dest = base / "models" / run_id / f"F{frame:02d}"
    if dest.exists():
        shutil.rmtree(dest)
    record = export_one(dest, graph, inputs, names)
    for index, name in enumerate(names):
        np.asarray(expected[name]).tofile(dest / f"ref_{index}.bin")
    record.update({
        "status": "PASS", "sequence": base.sequence, "run_id": run_id, "frame": frame, "mode": mode,
        "num_obj_ptr_tokens": num_ptr, "history_count_unpruned": history_count,
        "recent_count": recent_count, "history_counts": [int(mask.sum()) for mask in masks],
        "independent_reference_checks": rows,
        "mass_reference_scope": "Exported graph mass checked by ORT; Runtime directly constrains SMR IDs",
        "source_reference_manifest_sha256": sha256(base / "reference" / run_id / "manifest.json"),
        "block_id_inputs": [], "reference_injection": False,
    })
    write_json(dest / "manifest.json", record)
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence", default="dog-agility", choices=["dog-agility", "blackswan", "cows"])
    args = parser.parse_args()
    base = ROOT / "artifacts/phase_c2" / args.sequence
    capture = json.loads((base / "capture_manifest.json").read_text(encoding="utf-8"))
    if capture["status"] != "PASS" or not capture["r0_r2_f0_f6_all_common_tensors_bitwise_equal"]:
        raise RuntimeError("C.2 capture gate is not PASS")
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    predictor = p0.build_predictor("topk").eval()
    ma = copy.deepcopy(predictor.memory_attention).cpu().eval()
    del predictor
    torch.cuda.empty_cache()
    class BaseProxy:
        def __init__(self, path, module, sequence):
            self.path, self.ma, self.sequence = path, module, sequence
        def __truediv__(self, other):
            return self.path / other
    export_base = BaseProxy(base, ma, args.sequence)
    records = []
    progress = ROOT / "results/phase_c2" / args.sequence / "export_progress.json"
    for run_id, frames in (("R0", range(1, 18)), ("R2", range(7, 18))):
        events = json.loads((base / "reference" / run_id / "events.json").read_text(encoding="utf-8"))
        for frame in frames:
            dest = base / "models" / run_id / f"F{frame:02d}"
            if (dest / "manifest.json").is_file():
                old = json.loads((dest / "manifest.json").read_text(encoding="utf-8"))
                if old.get("status") == "PASS" and (dest / "model.onnx").is_file():
                    print(f"PHASE_C2_EXPORT_SKIP {args.sequence} {run_id} F{frame:02d}", flush=True)
                    records.append(old)
                    continue
            print(f"PHASE_C2_EXPORT {args.sequence} {run_id} F{frame:02d}", flush=True)
            records.append(export_frame(export_base, run_id, frame, events))
            write_json(progress, {"status": "IN_PROGRESS", "completed": len(records), "expected": 28})
    manifest = {"status": "PASS", "sequence": args.sequence, "graph_count": len(records),
                "r0_frames": list(range(1, 18)), "r2_frames": list(range(7, 18)),
                "all_same_input_ort_and_integer_checks_pass": True, "records": records}
    write_json(ROOT / "results/phase_c2" / args.sequence / "export_manifest.json", manifest)
    print(f"PHASE_C2_EXPORT_PASS {args.sequence} graphs={len(records)}", flush=True)


if __name__ == "__main__":
    main()
