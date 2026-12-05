"""Export and validate Phase C serial online graphs on immutable real traces."""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys
import traceback
from datetime import datetime, timezone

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
from export_replay import Trace, prepare_inputs  # noqa: E402
from phase_c_graph import make_phase_c_graph, phase_c_output_names  # noqa: E402
from phase_c_reference import dense_reference, online_reference  # noqa: E402

OUT = ROOT / "artifacts/phase_c_models"
RESULTS = ROOT / "results/phase_c"
CASES = ["bike_f07_o0", "blackswan_f25_o0", "dogsjump_f33_o2", "cows_f52_o0"]
DEVELOPMENT = "development_dogagility_f07_o0"
MODES = ("C0", "C1", "C2")


def remove_readonly(func, path, exc):
    Path(path).chmod(0o666)
    func(path)


def write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def check(actual, expected, name: str, case_id: str, mode: str) -> dict:
    array = expected.detach().cpu().numpy() if torch.is_tensor(expected) else np.asarray(expected)
    integer = array.dtype.kind in "iu"
    row = np_metrics(actual, array, integer=integer)
    row.update({"case_id": case_id, "mode": mode, "output": name})
    if integer and not row["exact_equal"]:
        raise RuntimeError(f"Integer reference mismatch {case_id}/{mode}/{name}: {row}")
    if not integer and not row["pass"]:
        raise RuntimeError(f"Float reference mismatch {case_id}/{mode}/{name}: {row}")
    return row


def export_case(case_id: str, modes: list[str], retry: bool = False, skip_ort: bool = False):
    trace = Trace(case_id)
    for record in trace.manifest["tensors"]:
        trace.verify_file(record["name"])
    diagnostic = case_id == DEVELOPMENT
    history_masks = [trace.numpy(f"layer{layer}/history_mask").astype(bool) for layer in range(4)]
    num_ptr = int(trace.manifest["target_events"][0]["num_obj_ptr_tokens"])
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    predictor = p0.build_predictor("topk").eval()
    started = datetime.now(timezone.utc).isoformat()
    case_root = OUT / case_id
    if case_root.exists():
        if not retry:
            raise RuntimeError(f"Output exists; use --retry-incomplete after review: {case_root}")
        shutil.rmtree(case_root, onexc=remove_readonly)
    case_root.mkdir(parents=True)
    references, events = {}, {}
    rows, direct_rows, records = [], [], []
    try:
        for mode in modes:
            print(f"PHASE_C_REFERENCE {case_id} {mode} diagnostic={diagnostic}", flush=True)
            if mode == "C0":
                references[mode] = dense_reference(predictor, trace)
                events[mode] = []
            else:
                references[mode], events[mode] = online_reference(predictor, trace, mode, diagnostic=diagnostic)
        base_cpu = copy.deepcopy(predictor.memory_attention).cpu().eval()
        del predictor
        torch.cuda.empty_cache()
        if "C1" in references and "C2" in references:
            names = sorted(set(references["C1"]) & set(references["C2"]))
            for name in names:
                try:
                    row = check(references["C2"][name], references["C1"][name], name, case_id, "C2_vs_C1")
                except RuntimeError as error:
                    write_csv(case_root / "failed_p0_p1_direct.csv", [{"error": str(error), "output": name}])
                    raise
                row["comparison"] = "independent PyTorch P1 Runtime versus P0 Runtime"
                direct_rows.append(row)
        for mode in modes:
            print(f"PHASE_C_GRAPH {case_id} {mode}", flush=True)
            inputs, _, _ = prepare_inputs(trace, "A0", [np.arange(256, dtype=np.int64) for _ in range(4)])
            if any("block" in name or "token" in name for name in inputs):
                raise RuntimeError("Phase C graphs must not consume Block or Token IDs")
            graph = make_phase_c_graph(base_cpu, mode, history_masks, num_ptr, diagnostic=diagnostic)
            names = phase_c_output_names(mode, diagnostic)
            references[mode] = {name: references[mode][name] for name in names}
            if set(names) != set(references[mode]):
                missing = {"graph": sorted(set(names) - set(references[mode])),
                           "reference": sorted(set(references[mode]) - set(names))}
                raise RuntimeError(f"Reference/output name mismatch {case_id}/{mode}: {missing}")
            args = [torch.from_numpy(inputs[name]) for name in inputs]
            with torch.inference_mode():
                raw = graph(*args)
            actual = list(raw) if isinstance(raw, (tuple, list)) else [raw]
            if len(actual) != len(names):
                raise RuntimeError(f"Graph output count mismatch {case_id}/{mode}")
            for name, value in zip(names, actual):
                row = check(value, references[mode][name], name, case_id, mode)
                row["reference"] = "original E0 Runtime" if mode == "C0" else "independent online PyTorch S64 Runtime"
                rows.append(row)
            dest = case_root / mode
            record = export_one(dest, graph, inputs, names)
            # Device references are the independent Runtime tensors, not merely
            # the graph's own outputs. ORT was already checked against the graph.
            for index, name in enumerate(names):
                np.asarray(references[mode][name]).tofile(dest / f"ref_{index}.bin")
            record.update({
                "status": "PASS", "case_id": case_id, "mode": mode, "diagnostic": diagnostic,
                "serial_layers": 4, "online_selection": mode != "C0",
                "projection_path": "E0" if mode == "C0" else "P0" if mode == "C1" else "P1",
                "block_id_inputs": [], "injected_downstream_features": False,
                "source_trace_manifest_sha256": sha256(trace.root / "trace_manifest.json"),
                "reference_source": "original E0" if mode == "C0" else "PyTorch S64 Runtime " + ("P0" if mode == "C1" else "P1"),
                "external_input_logical_bytes": int(sum(value.nbytes for value in inputs.values())),
                "external_output_logical_bytes": int(sum(np.asarray(references[mode][name]).nbytes for name in names)),
                "atol": 1e-4, "rtol": 1e-4,
                "runtime_reference_checks": [row for row in rows if row["case_id"] == case_id and row["mode"] == mode],
            })
            write_json(dest / "manifest.json", record)
            records.append(record)
            write_json(case_root / "export_progress.json", {"status": "IN_PROGRESS", "records": records})
        write_csv(case_root / "pytorch_graph_vs_runtime.csv", rows)
        write_csv(case_root / "p0_p1_direct_equivalence.csv", direct_rows)
        manifest = {
            "contract": "V3-MVP05-C-online-serial-v1", "status": "PASS", "case_id": case_id,
            "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(),
            "protocol_sha256": sha256(ROOT / "configs/phase_c_protocol.json"),
            "source_sha256": {
                "phase_c_graph": sha256(HERE / "phase_c_graph.py"),
                "phase_c_reference": sha256(HERE / "phase_c_reference.py"),
                "sampled_runtime": sha256(HERE / "sampled_runtime.py"),
                "checkpoint": sha256(Path(p0.CKPT)),
            },
            "records": records, "p0_p1_direct_checks": direct_rows,
            "runtime_events": {mode: events[mode] for mode in modes},
            "current_layer_output_feeds_next_layer": True,
            "all_4096_formal_queries": True,
            "all_outputs_pass_strict_tolerance": True,
        }
        write_json(case_root / "export_manifest.json", manifest)
        write_json(RESULTS / f"export_{case_id}.json", manifest)
        print(f"PHASE_C_EXPORT_PASS {case_id} modes={modes}", flush=True)
    except Exception as error:
        failure = {"status": "FAIL", "case_id": case_id, "error": f"{type(error).__name__}: {error}",
                   "traceback": traceback.format_exc()}
        write_json(case_root / "failure.json", failure)
        write_json(RESULTS / "failures" / f"export_{case_id}.json", failure)
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", required=True)
    parser.add_argument("--modes", default="C0,C1,C2")
    parser.add_argument("--retry-incomplete", action="store_true")
    args = parser.parse_args()
    if args.case not in CASES + [DEVELOPMENT]:
        raise SystemExit("Unregistered case")
    modes = args.modes.split(",")
    if not modes or any(mode not in MODES for mode in modes):
        raise SystemExit("Invalid modes")
    export_case(args.case, modes, args.retry_incomplete)


if __name__ == "__main__":
    main()
