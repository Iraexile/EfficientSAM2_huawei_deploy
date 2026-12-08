"""CAT-02A v2.0. Windows CPU replay. See the report for the fixed build and CLI."""
import argparse
import csv
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import time
import winreg

os.environ.update(OMP_WAIT_POLICY="PASSIVE", KMP_BLOCKTIME="0", OMP_DYNAMIC="FALSE",
                  OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
import numpy as np
import torch
from torch.nn.functional import linear

HERE = Path(__file__).resolve().parent
MODES = ["dense", "split_mkl", "q1_tile", "q4_tile", "q1_run", "q4_run"]
clock = time.perf_counter_ns


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def pin():
    kernel = ct.windll.kernel32
    kernel.GetCurrentProcess.restype = ct.c_void_p
    kernel.SetProcessAffinityMask.argtypes = [ct.c_void_p, ct.c_size_t]
    kernel.GetProcessAffinityMask.argtypes = [ct.c_void_p, ct.POINTER(ct.c_size_t), ct.POINTER(ct.c_size_t)]
    proc = kernel.GetCurrentProcess()
    mask, system = ct.c_size_t(), ct.c_size_t()
    assert kernel.SetProcessAffinityMask(proc, 15)
    assert kernel.GetProcessAffinityMask(proc, ct.byref(mask), ct.byref(system)) and mask.value == 15
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)


def load_dll():
    compiler = Path(shutil.which("g++")).resolve()
    directory = os.add_dll_directory(str(compiler.parent))
    lib = ct.CDLL(str(HERE / "conditional_pv.dll"))
    lib.plan.argtypes = [ct.c_void_p, ct.c_bool, ct.c_void_p, ct.c_void_p]
    lib.pv.argtypes = [ct.c_int, ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_void_p]
    return lib, directory


def topology(case):
    blocks = set(case["block_ids"])
    assert len(blocks) == len(case["block_ids"]) == 128 and min(blocks) >= 0 and max(blocks) < 256
    return sum(b % 16 == 0 or b - 1 not in blocks for b in blocks)


def token_ids(blocks):
    return sorted(4 * (b // 16) * 64 + 4 * (b % 16) + 64 * y + x
                  for b in blocks for y in range(4) for x in range(4))


def load_case(case, root):
    path = root / "cases" / case["case_id"] / "replay.npz"
    with path.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == case["replay_file_record"]["sha256"]
    meta = json.loads(path.with_name("meta.json").read_text())
    assert all(meta[key] == case[key] for key in ("case_id", "block_ids", "recent_score_start", "shape_dtype"))
    names = ("q_post", "k_full_post", "v_full_post", "k_selected_post", "v_selected_post",
             "recent_scores", "recent_v", "output_ref", "out_proj_weight", "out_proj_bias")
    with np.load(path, allow_pickle=False) as z:
        d = {name: torch.from_numpy(np.ascontiguousarray(z[name].squeeze())) for name in names}
    assert all(x.dtype == torch.float32 for x in d.values())
    assert d["q_post"].shape == (4096, 256)
    assert d["k_full_post"].shape == d["v_full_post"].shape == (9276, 256)
    assert d["k_selected_post"].shape == d["v_selected_post"].shape == (7228, 256)
    d["blocks"] = np.array(case["block_ids"], dtype=np.int32)
    d["recent"] = case["recent_score_start"]
    assert d["recent"] == 3068 and case["num_obj_ptr_tokens"] == 64
    return d


def make_plan(lib, blocks, join):
    idx = torch.empty(2048, dtype=torch.int64)
    spans = np.empty((512, 3), dtype=np.int32)
    count = lib.plan(blocks.ctypes.data, join, idx.data_ptr(), spans.ctypes.data)
    return idx, spans, count


def run(lib, d, mode):
    t0 = clock()
    idx, spans, count = make_plan(lib, d["blocks"], mode.endswith("_run"))
    t1 = clock()
    dense_v = mode in ("dense", "split_mkl")
    k = torch.cat((d["k_full_post"].index_select(0, idx), d["k_full_post"][4096:]))
    if dense_v:
        v = torch.cat((d["v_full_post"].index_select(0, idx), d["v_full_post"][4096:]))
    t2 = clock()
    scores = (d["q_post"] @ k.T) * (1 / 16)
    recent = scores[:, d["recent"]:d["recent"] + 4096].contiguous()
    prob = scores.softmax(dim=-1)
    t3 = clock()
    team = 0
    if mode == "dense":
        att = prob @ v
    elif mode == "split_mkl":
        att = prob[:, :2048] @ v[:2048]
    else:
        att = torch.empty((4096, 256))
        team = lib.pv(int(mode[1]), prob.data_ptr(), prob.stride(0), d["v_full_post"].data_ptr(),
                      spans.ctypes.data, count, att.data_ptr())
        assert team == 4
    t4 = clock()
    if mode != "dense":
        other = v[2048:] if dense_v else d["v_full_post"][4096:]
        att.add_(prob[:, 2048:] @ other)
    output = linear(att, d["out_proj_weight"], d["out_proj_bias"])
    t5 = clock()
    return output, recent, dict(plan_ms=(t1-t0)/1e6, pack_ms=(t2-t1)/1e6,
        scores_recent_softmax_ms=(t3-t2)/1e6, pv_ms=(t4-t3)/1e6,
        remainder_ms=(t5-t4)/1e6, total_ms=(t5-t0)/1e6, team=team, spans=count)


def smr(scores):
    mass = scores.softmax(dim=-1).mean(dim=0)
    ids = mass.topk(205).indices
    return ids[:204], float(mass[ids[203]] - mass[ids[204]])


def diagnostics(lib, d, case):
    expected = torch.tensor(token_ids(case["block_ids"]))
    assert len(expected.unique()) == 2048
    for join in (False, True):
        idx, spans, n = make_plan(lib, d["blocks"], join)
        assert torch.equal(idx, expected) and n == (4 * topology(case) if join else 512)
        expanded = [s + k for s, _, length in spans[:n].tolist() for k in range(length)]
        packed = [s + k for _, s, length in spans[:n].tolist() for k in range(length)]
        assert expanded == expected.tolist() and packed == list(range(2048))
    ids = torch.cat((expected, torch.arange(4096, 9276)))
    kv_errors = {key: float((d[key + "_full_post"][ids] - d[key + "_selected_post"]).abs().max())
                 for key in ("k", "v")}
    recent_v_error = float((d["v_full_post"][4096+1020:4096+1020+4096] - d["recent_v"]).abs().max())
    assert max(*kv_errors.values(), recent_v_error) <= 1e-4
    ref, raw, _ = run(lib, d, "dense")
    ranked, margin = smr(raw)
    checks = []
    for mode in MODES + ["captured_P1"]:
        if mode == "captured_P1":
            out, rec = d["output_ref"], d["recent_scores"]
        else:
            out, rec, _ = run(lib, d, mode)
        abs_err = float((out - ref).abs().max())
        norm = abs_err / float(ref.abs().max())
        err = float((rec - raw).abs().max())
        rank, _ = smr(rec)
        diff = int((rank != ranked).sum())
        set_diff = len(set(rank.tolist()) - set(ranked.tolist()))
        checks.append(dict(mode=mode, abs=abs_err, normalized=norm, raw_score_abs=err,
                           rank_diff=diff, set_diff=set_diff))
    return dict(case_id=case["case_id"], topology=topology(case), sha256=case["replay_file_record"]["sha256"],
                selected_kv_max_abs=kv_errors, recent_v_max_abs=recent_v_error,
                smr_cutoff_margin=margin, checks=checks)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--private", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    pin()
    lib, dll_directory = load_dll()
    cases = json.loads(args.manifest.read_text())["cases"]
    ordered = sorted(cases, key=lambda c: (topology(c), c["case_id"]))
    assert len(ordered) == 72
    chosen = [ordered[0], ordered[-1]]
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
        cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0]
    save(args.out / "design.json", dict(
        cases=[(c["case_id"], topology(c)) for c in ordered], selected=[c["case_id"] for c in chosen],
        cpu=cpu, os=platform.platform(), python=platform.python_version(), torch=torch.__version__,
        numpy=np.__version__, torch_build=torch.__config__.parallel_info(), affinity_mask=15,
        compiler=subprocess.check_output(["g++", "-dumpfullversion"], text=True).strip(),
        modes=MODES, order="six rotations of Williams base [0,1,5,2,4,3]; reverse for second case"))
    for case_no, case in enumerate(chosen):
        data = load_case(case, args.private)
        checks = diagnostics(lib, data, case)
        save(args.out / (case["case_id"] + ".json"), checks)
        assert all(max(row["abs"], row["normalized"], row["raw_score_abs"]) <= 1e-4 and
                   row["rank_diff"] == 0 for row in checks["checks"]), checks
        print("verified", case["case_id"], flush=True)
        with (args.out / (case["case_id"] + ".csv")).open("w", newline="") as stream:
            writer = None
            for repeat in range(6):
                ordering = [(x + repeat) % 6 for x in (0, 1, 5, 2, 4, 3)]
                if case_no:
                    ordering.reverse()
                for slot, mode_id in enumerate(ordering):
                    mode = MODES[mode_id]
                    out, recent, times = run(lib, data, mode)
                    del out, recent
                    row = dict(case_id=case["case_id"], repeat=repeat, slot=slot, mode=mode, **times)
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    stream.flush()
        print("timed", case["case_id"], flush=True)
    dll_directory.close()


if __name__ == "__main__":
    with torch.inference_mode():
        main()

