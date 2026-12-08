"""One post-screen discrimination: explicit four-token unroll vs generic runs."""
import argparse
import csv
import itertools
import json
from pathlib import Path
import replay
import torch


def check(lib, data, label, prob):
    start = replay.clock()
    _, spans, n = replay.make_plan(lib, data["blocks"], label == "run")
    planned = replay.clock()
    out = torch.empty((4096, 256))
    args = (prob.data_ptr(), prob.stride(0), data["v_full_post"].data_ptr(),
            spans.ctypes.data, n, out.data_ptr())
    if label == "fixed":
        assert n == 512
        team = lib.pv_fixed4(*args)
    else:
        team = lib.pv(4, *args)
    end = replay.clock()
    assert team == 4
    return out, dict(plan_ms=(planned-start)/1e6, kernel_ms=(end-planned)/1e6,
                     total_ms=(end-start)/1e6)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--private", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cases = json.loads(args.manifest.read_text())["cases"]
    chosen = json.loads((args.out/"design.json").read_text())["selected"]
    replay.pin()
    lib, directory = replay.load_dll()
    lib.pv_fixed4.argtypes = lib.pv.argtypes[1:]
    with (args.out/"fixed_tile_check.csv").open("w", newline="") as f:
        writer = None
        for case_id in chosen:
            data = replay.load_case(next(c for c in cases if c["case_id"] == case_id), args.private)
            prob = ((data["q_post"] @ data["k_selected_post"].T) / 16).softmax(-1)
            reference, _ = check(lib, data, "tile", prob)
            for label in ("fixed", "run"):
                candidate, _ = check(lib, data, label, prob)
                assert torch.equal(candidate, reference)
            for repeat, order in enumerate(itertools.permutations(("tile", "fixed", "run"))):
                for slot, label in enumerate(order):
                    _, times = check(lib, data, label, prob)
                    row = dict(case_id=case_id, repeat=repeat, slot=slot, mode=label,
                               exact_vs_tile=True, **times)
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    f.flush()
    directory.close()


if __name__ == "__main__":
    with torch.inference_mode():
        main()

