"""Export F1-F7 video graphs and validate final MA, online IDs and SMR IDs."""
from __future__ import annotations

import copy
import csv
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WORKSPACE = ROOT.parents[2]
SM = WORKSPACE / "pc" / "structured_memory"
for path in (HERE, SM, WORKSPACE):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import p0_smr_trace as p0  # noqa: E402
from export_b1 import export_one, np_metrics, sha256, write_json  # noqa: E402
from phase_c_video_graph import PhaseCVideoGraph, video_output_names  # noqa: E402

REF = ROOT / "artifacts/phase_c_video/reference"
OUT = ROOT / "artifacts/phase_c_video_models"
RESULTS = ROOT / "results/phase_c/video"


def check(actual, expected, name):
    expected = np.asarray(expected)
    integer = expected.dtype.kind in "iu"
    row = np_metrics(actual, expected, integer=integer)
    row["output"] = name
    if integer and not row["exact_equal"]:
        raise RuntimeError(f"Video integer mismatch {name}: {row}")
    if not integer and not row["pass"]:
        raise RuntimeError(f"Video float mismatch {name}: {row}")
    return row


def main():
    events = json.loads((REF / "events.json").read_text(encoding="utf-8"))
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    predictor = p0.build_predictor("topk").eval()
    base = copy.deepcopy(predictor.memory_attention).cpu().eval()
    del predictor
    torch.cuda.empty_cache()
    records = []
    for frame in range(1, 8):
        source = REF / f"F{frame:02d}"
        mode = "C2" if frame == 7 else "C0"
        print(f"PHASE_C_VIDEO_EXPORT F{frame:02d} {mode}", flush=True)
        memory = np.load(source / "memory.npy", allow_pickle=False)
        memory_pos = np.load(source / "memory_pos.npy", allow_pickle=False)
        num_ptr = int(memory.shape[0] - 4096 * (1 + min(frame - 1, 6)))
        captured_masks = [np.load(source / f"history_mask{layer}.npy", allow_pickle=False).astype(bool) for layer in range(4)]
        if mode == "C2":
            history_count, recent_count = 20480, 4096
            masks = captured_masks
        else:
            history_count, recent_count = min(frame - 1, 6) * 4096, 0
            masks = []
            for layer in range(4):
                if frame == 6:
                    mask = captured_masks[layer]
                else:
                    mask = np.zeros(20480, dtype=bool)
                    mask[:history_count] = True
                masks.append(mask)
        history = memory[4096:4096 + history_count]
        history_pos = memory_pos[4096:4096 + history_count]
        recent = memory[4096 + history_count:4096 + history_count + recent_count]
        recent_pos = memory_pos[4096 + history_count:4096 + history_count + recent_count]
        pointer = memory[4096 + history_count + recent_count:]
        pointer_pos = memory_pos[4096 + history_count + recent_count:]
        inputs = {
            "curr": np.load(source / "curr.npy", allow_pickle=False),
            "curr_pos": np.load(source / "curr_pos.npy", allow_pickle=False),
        }
        for layer, mask in enumerate(masks):
            inputs[f"memory{layer}"] = np.ascontiguousarray(np.concatenate((
                memory[:4096], history[mask[:history_count]], recent, pointer,
            ), axis=0))
            inputs[f"memory_pos{layer}"] = np.ascontiguousarray(np.concatenate((
                memory_pos[:4096], history_pos[mask[:history_count]], recent_pos, pointer_pos,
            ), axis=0))
        smr_fifo_update = frame >= 2
        graph = PhaseCVideoGraph(base, mode, masks, num_ptr, smr_fifo_update=smr_fifo_update).eval()
        names = video_output_names(mode, smr_fifo_update)
        args = [torch.from_numpy(value) for value in inputs.values()]
        with torch.inference_mode():
            actual = list(graph(*args))
        expected = {"output": np.load(source / "output.npy", allow_pickle=False)}
        if mode == "C2":
            for layer in range(4):
                matched = [event for event in events if int(event["frame"]) == frame and int(event["layer"]) == layer]
                if len(matched) != 1:
                    raise RuntimeError(f"Missing F7 L{layer} online selection")
                expected[f"block_ids{layer}"] = np.asarray(matched[0]["block_ids"], dtype=np.int64)
        if smr_fifo_update:
            for layer in range(4):
                generated = np.load(REF / f"F{frame:02d}_generated_mask_o0_l{layer}.npy", allow_pickle=False)
                expected[f"smr_token_ids{layer}"] = np.nonzero(generated)[0].astype(np.int64)
                if len(expected[f"smr_token_ids{layer}"]) != 204:
                    raise RuntimeError(f"Original SMR count changed F{frame} L{layer}")
        rows = [check(value, expected[name], name) for name, value in zip(names, actual)]
        dest = OUT / f"F{frame:02d}"
        if dest.exists():
            shutil.rmtree(dest)
        record = export_one(dest, graph, inputs, names)
        for index, name in enumerate(names):
            np.asarray(expected[name]).tofile(dest / f"ref_{index}.bin")
        record.update({
            "status": "PASS", "frame": frame, "mode": mode, "num_obj_ptr_tokens": num_ptr,
            "history_counts": [int(mask.sum()) for mask in masks],
            "independent_reference_checks": rows,
            "smr_policy": "softmax recent scores, query mean, Top-204; five-entry FIFO in native orchestration",
            "source_reference_manifest_sha256": sha256(REF / "manifest.json"),
            "block_id_inputs": [],
        })
        write_json(dest / "manifest.json", record)
        records.append(record)
        write_json(RESULTS / "video_export_progress.json", {"status": "IN_PROGRESS", "records": records})
    write_json(RESULTS / "video_export_manifest.json", {
        "status": "PASS", "frames": [1, 2, 3, 4, 5, 6, 7], "records": records,
        "all_independent_references_pass": True,
    })
    print("PHASE_C_VIDEO_EXPORT_PASS frames=7", flush=True)


if __name__ == "__main__":
    main()
