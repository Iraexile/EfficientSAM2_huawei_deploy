"""Export projection/RoPE graph identities without publishing model weights."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re

from onnx_lite import consumers, load_graph, tensor_array

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PROJECTION = re.compile(r"(?:^|\.)layers\.([0-3])\.cross_attn_image\.([qkv])_proj\.(weight|bias)$")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    graph = load_graph(args.onnx)
    rows = []
    rope_candidates = []
    for name, tensor in sorted(graph["initializers"].items()):
        match = PROJECTION.search(name)
        raw = tensor["raw_data"]
        if match:
            layer, projection, parameter = match.groups()
            rows.append({
                "layer": int(layer), "projection": projection, "parameter": parameter,
                "name": name, "shape": "x".join(map(str, tensor["dims"])),
                "dtype": "float32" if tensor["data_type"] == 1 else str(tensor["data_type"]),
                "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest(),
                "consumers": ";".join(f"{item['op_type']}:{item['name']}" for item in consumers(graph, name)),
            })
        lowered = name.lower()
        rope_shape = tensor["dims"] in ([4096, 128], [28672, 128])
        if tensor["data_type"] == 1 and (rope_shape or "cos" in lowered or "sin" in lowered):
            rope_candidates.append({
                "name": name, "shape": tensor["dims"], "bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
                "consumers": consumers(graph, name),
            })
    for node in graph["nodes"]:
        for constant in node["constants"]:
            tensor = constant["tensor"]
            if tensor["data_type"] != 1 or tensor["dims"] not in ([4096, 128], [28672, 128]):
                continue
            value_name = node["outputs"][0]
            raw = tensor["raw_data"]
            rope_candidates.append({
                "name": value_name, "shape": tensor["dims"], "bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
                "consumers": consumers(graph, value_name),
            })
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "graph_projection_initializers.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    expected = {(layer, projection, parameter) for layer in range(4) for projection in "qkv" for parameter in ("weight", "bias")}
    observed = {(row["layer"], row["projection"], row["parameter"]) for row in rows}
    if observed != expected:
        raise RuntimeError(f"Projection initializer coverage mismatch: missing={sorted(expected - observed)}")
    distinct = {}
    for projection in "qkv":
        hashes = [row["sha256"] for row in rows if row["projection"] == projection and row["parameter"] == "weight"]
        distinct[f"{projection}_weight_hashes_distinct_across_four_layers"] = len(set(hashes)) == 4
    kv_shapes = sorted({row["shape"] for row in rows if row["projection"] in ("k", "v") and row["parameter"] == "weight"})
    summary = {
        "schema": "kvr00-onnx-projection-audit/v1",
        "model_sha256": graph["model_sha256"],
        "initializer_count": len(graph["initializers"]),
        "node_count": len(graph["nodes"]),
        "projection_initializer_count": len(rows),
        "kv_weight_shapes": kv_shapes,
        "all_kv_weights_256_by_64": kv_shapes == ["256x64"],
        **distinct,
        "rope_candidates": rope_candidates,
        "weights_published": False,
    }
    (args.output / "graph_projection_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
