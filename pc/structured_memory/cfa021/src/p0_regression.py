"""P0: reproduce duplicate projection, verify the fix and real recent/SMR contract."""
import argparse
import importlib.util
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa

import common
import run_c as fixed

cfa = common.cfa
DENSE = cfa.attention


def load_old(path):
    spec = importlib.util.spec_from_file_location("cfa02_old_run_c", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def synthetic():
    torch.manual_seed(20261210)
    q = torch.randn(1, 1, 4096, 16)
    k = torch.randn(1, 1, 4096, 16)
    v = torch.randn(1, 1, 4096, 16)
    labels = np.arange(4096) // 256
    support = np.ones((4096, 256), dtype=bool)
    project = torch.nn.Linear(16, 16)
    with torch.no_grad():
        project.weight.copy_(torch.randn(16, 16) * .1)
        project.bias.copy_(torch.randn(16) * .1)
    counts = {"calls": 0}
    def count(module, args, output):
        counts["calls"] += 1
    handle = project.register_forward_hook(count)
    observed, _ = fixed.grouped_attention(q, k, v, labels, support, project)
    reference = fixed.dense_attention(q, k, v, project)
    raw, _ = fixed.grouped_attention_core(q, k, v, labels, support)
    handle.remove()
    check = cfa.differences(observed, reference)
    assert check["pass"] and counts["calls"] == 2  # one grouped wrapper + one dense wrapper
    assert raw.shape == q.shape
    return dict(pass_=check["pass"], max_abs=check["max_abs"], projection_calls_grouped_plus_dense=counts["calls"],
                nonidentity_weight_norm=float(project.weight.norm()), nonzero_bias_norm=float(project.bias.norm()))


def s64_scores(runner, data, detail):
    layer_state = detail["self_data"][4] + runner.ma.layers[0].dropout1(detail["self_data"][3])  # replaced below
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workspace", required=True, type=Path)
    p.add_argument("--assets", required=True, type=Path)
    p.add_argument("--private-ab", required=True, type=Path)
    p.add_argument("--old-run-c", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--private", required=True, type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.private.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4); torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    synthetic_result = synthetic()
    old = load_old(args.old_run_c)
    runner = cfa.Replay(args.workspace)
    data, manifest = cfa.load_case(args.assets, "dog", 7)
    labels = np.load(args.private_ab / "plans_dog_F07_L2.npz")["t0.995_g16_B2_fixed"]
    support = np.ones((4096, 256), dtype=bool)
    results = {}

    def execute(kind, preserve=True):
        raw, projected, counts = {}, {}, {i: 0 for i in range(4)}
        handles = []
        for layer in range(4):
            module = runner.ma.layers[layer].self_attn.out_proj
            def hook(module, args, output, layer=layer):
                counts[layer] += 1
                raw[layer] = args[0].detach().numpy().copy()
                projected[layer] = output.detach().numpy().copy()
            handles.append(module.register_forward_hook(hook))
        counter = {"self": 0}
        def attention(q, k, v, mode, pointers=None):
            if pointers is not None:
                return DENSE(q, k, v, "dense", pointers)
            layer = counter["self"]; counter["self"] += 1
            if layer != 2:
                return sdpa(q, k, v, dropout_p=0), None
            if kind == "old":
                result, _ = old.grouped_attention(q, k, v, labels, support,
                    runner.ma.layers[layer].self_attn.out_proj)
                return result[:, None], None
            result, _ = fixed.grouped_attention_core(q, k, v, labels, support, preserve_key_order=preserve)
            return result, None
        with patch.object(cfa, "attention", attention):
            output, details = runner.run(data, inspect=True)
        for handle in handles:
            handle.remove()
        return output, details, raw, projected, counts

    baseline = execute("baseline")
    for kind in ("old", "fixed", "fixed_block_major"):
        observed = execute(kind, preserve=(kind != "fixed_block_major"))
        arrays = {}
        per_layer = []
        for layer in range(4):
            arrays[f"ma_{kind}"] = observed[0].numpy()
            arrays[f"recent_{kind}_l{layer}"] = observed[1][layer]["recent"].numpy()
            per_layer.append(dict(layer=layer, projection_calls=observed[4][layer],
                raw_max_abs_vs_baseline=float(np.max(np.abs(observed[2][layer] - baseline[2][layer]))),
                projected_max_abs_vs_baseline=float(np.max(np.abs(observed[3][layer] - baseline[3][layer]))),
                residual_norm_mean=float(observed[1][layer]["self_data"][4].norm(dim=-1).mean()),
                s64_ids_equal=np.array_equal(observed[1][layer]["block"], baseline[1][layer]["block"]),
                smr_order_equal=torch.equal(observed[1][layer]["smr"], baseline[1][layer]["smr"]),
                smr_set_equal=torch.equal(observed[1][layer]["smr"].sort().values, baseline[1][layer]["smr"].sort().values)))
        check = cfa.differences(observed[0], baseline[0])
        results[kind] = dict(ma=check, projection_calls=observed[4], layers=per_layer,
            block_ids={str(layer): observed[1][layer]["block"].tolist() for layer in range(4)})
        np.savez(args.private / f"dog_F07_L2_tau100_{kind}.npz", **arrays)
        print(kind, check, observed[4], flush=True)
    assert results["old"]["ma"]["max_abs"] > 3.0
    assert results["fixed"]["ma"]["pass"]
    assert results["fixed"]["projection_calls"] == {0: 1, 1: 1, 2: 1, 3: 1}
    assert results["old"]["projection_calls"][2] == 2
    summary = dict(schema="cfa021-p0-regression/v1", case="dog F07, L2, tau=1, fixed g=16/macro",
        synthetic=synthetic_result, baseline_projection_calls=baseline[4], variants=results,
        input_manifest_sha256=manifest["manifest_sha256"],
        private_files=[dict(path=p.name, bytes=p.stat().st_size, sha256=common.sha(p)) for p in args.private.glob("*.npz")])
    (args.out / "p0_regression.json").write_bytes((json.dumps(summary, indent=2) + "\n").encode())


if __name__ == "__main__":
    with torch.inference_mode():
        main()
