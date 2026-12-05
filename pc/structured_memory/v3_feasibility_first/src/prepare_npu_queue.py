"""Create fixed-ID NPU smoke/ABBA queues using hard links."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODELS = ROOT / "artifacts/track_b/models"
QUEUE = ROOT / "artifacts/track_b/npu_queue"


def remove_readonly(func, path, exc):
    Path(path).chmod(0o666)
    func(path)


def link(source: Path, destination: Path):
    if destination.exists():
        destination.chmod(0o666); destination.unlink()
    try: destination.hardlink_to(source)
    except OSError: shutil.copy2(source, destination)


def add_job(case: str, name: str, warm: int):
    source = MODELS / case
    if not (source / "model_npu.omc").is_file(): raise FileNotFoundError(source / "model_npu.omc")
    destination = QUEUE / name; destination.mkdir(parents=True, exist_ok=True)
    link(source / "model_npu.omc", destination / "model.omc")
    for item in sorted(source.glob("input_*.bin")): link(item, destination / item.name)
    (destination / "warm.txt").write_text(f"{warm}\n", encoding="ascii")
    (destination / "job.json").write_text(json.dumps({"case_id": case, "warm": warm, "backend": "HIAI_F", "fallback_disabled": True}, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", default="single_U50_pre")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--pair", action="store_true")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--warm", type=int, default=10)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    if args.tag and (not args.tag.replace("_", "").replace("-", "").isalnum() or args.tag.startswith(("-", "_"))):
        raise SystemExit("invalid --tag")
    prefix = f"{args.tag}_" if args.tag else ""
    if QUEUE.exists(): shutil.rmtree(QUEUE, onexc=remove_readonly)
    QUEUE.mkdir(parents=True)
    cases = args.cases.split(",")
    if args.smoke:
        for case in cases: add_job(case, "smoke_" + case, 1)
    elif args.pair:
        if len(cases) != 2: raise SystemExit("--pair requires A,B")
        a, b = cases
        for round_id in range(1, args.rounds + 1):
            for position, case in enumerate((a, b, b, a)):
                add_job(case, f"{prefix}r{round_id}_{position}_{case}", args.warm)
    else:
        for case in cases:
            for round_id in range(1, args.rounds + 1): add_job(case, f"{prefix}r{round_id}_{case}", args.warm)
    print("Prepared", len(list(QUEUE.iterdir())), "NPU jobs")


if __name__ == "__main__": main()
