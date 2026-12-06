"""Export F7 E0/C2 diagnostic graphs with native SMR mass references."""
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
        raise RuntimeError(f"Video integer mismatch {name}: {row}")
    if not integer and not row["pass"]:
        raise RuntimeError(f"Video float mismatch {name}: {row}")
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("C0", "C2"), required=True)
    parser.add_argument("--retry", action="store_true")
    args = parser.parse_args()
    mode = args.mode
    ref = ROOT / ("artifacts/phase_c1_video/e0_reference" if mode == "C0" else "artifacts/phase_c_video/reference")
    out = ROOT / f"artifacts/phase_c1_video_models/{mode}/F07"
    result_path = ROOT / f"results/phase_c1/video/export_f07_{mode.lower()}.json"
    if out.exists():
        if not args.retry:
            raise RuntimeError(f"Output exists: {out}")
        shutil.rmtree(out)
    source = ref / "F07"
    memory = np.load(source / "memory.npy", allow_pickle=False)
    memory_pos = np.load(source / "memory_pos.npy", allow_pickle=False)
    num_ptr = int(memory.shape[0] - 4096 * 7)
    masks = [np.load(source / f"history_mask{layer}.npy", allow_pickle=False).astype(bool) for layer in range(4)]
    history_count = 20480
    recent_count = 4096 if mode == "C2" else 0
    history = memory[4096:4096 + history_count]
    history_pos = memory_pos[4096:4096 + history_count]
    recent = memory[4096 + history_count:4096 + history_count + recent_count]
    recent_pos = memory_pos[4096 + history_count:4096 + history_count + recent_count]
    pointer = memory[4096 + history_count + recent_count:]
    pointer_pos = memory_pos[4096 + history_count + recent_count:]
    inputs = {"curr": np.load(source / "curr.npy", allow_pickle=False),
              "curr_pos": np.load(source / "curr_pos.npy", allow_pickle=False)}
    for layer, mask in enumerate(masks):
        inputs[f"memory{layer}"] = np.ascontiguousarray(np.concatenate((memory[:4096], history[mask], recent, pointer), axis=0))
        inputs[f"memory_pos{layer}"] = np.ascontiguousarray(np.concatenate((memory_pos[:4096], history_pos[mask], recent_pos, pointer_pos), axis=0))
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    predictor = p0.build_predictor("topk").eval()
    base = copy.deepcopy(predictor.memory_attention).cpu().eval()
    del predictor
    torch.cuda.empty_cache()
    graph = PhaseCVideoGraph(base, mode, masks, num_ptr, smr_fifo_update=True, include_smr_mass=True).eval()
    names = video_output_names(mode, True, include_smr_mass=True)
    with torch.inference_mode():
        actual = list(graph(*(torch.from_numpy(value) for value in inputs.values())))
    expected = {"output": np.load(source / "output.npy", allow_pickle=False)}
    for layer in range(4):
        generated = np.load(ref / f"F07_generated_mask_o0_l{layer}.npy", allow_pickle=False)
        expected[f"smr_token_ids{layer}"] = np.nonzero(generated)[0].astype(np.int64)
        if len(expected[f"smr_token_ids{layer}"]) != 204:
            raise RuntimeError("Original SMR count changed")
    if mode == "C2":
        events = json.loads((ref / "events.json").read_text(encoding="utf-8"))
        for layer in range(4):
            matched = [event for event in events if int(event["frame"]) == 7 and int(event["layer"]) == layer]
            expected[f"block_ids{layer}"] = np.asarray(matched[0]["block_ids"], dtype=np.int64)
    rows = []
    for name, value in zip(names, actual):
        if name.startswith("smr_mass"):
            # Native score reference from the exported PyTorch graph. Final MA
            # and all integer IDs above remain independently checked against
            # the original causal Runtime; no self-check is used for those.
            continue
        rows.append(check(value, expected[name], name))
    record = export_one(out, graph, inputs, names)
    for index, name in enumerate(names):
        value = expected[name] if name in expected else actual[index].detach().numpy()
        np.asarray(value).tofile(out / f"ref_{index}.bin")
    record.update({
        "status": "PASS", "frame": 7, "mode": mode, "num_obj_ptr_tokens": num_ptr,
        "history_counts": [int(mask.sum()) for mask in masks],
        "independent_reference_checks": rows, "diagnostic_smr_mass_outputs": True,
        "smr_mass_reference": "exported PyTorch graph; MA and IDs independently matched to original causal Runtime",
        "source_reference_manifest_sha256": sha256(ref / "manifest.json"),
        "protocol_sha256": sha256(ROOT / "configs/phase_c1_protocol.json"),
        "block_id_inputs": [],
    })
    write_json(out / "manifest.json", record)
    write_json(result_path, record)
    print(f"PHASE_C1_F07_EXPORT_PASS {mode}", flush=True)


if __name__ == "__main__":
    main()
