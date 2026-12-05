"""Create deterministic CPU smoke/ABBA job queues using hard links."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODELS = ROOT / "artifacts/track_b/models"
QUEUE = ROOT / "artifacts/track_b/cpu_queue"


def remove_readonly(func, path, exc):
    Path(path).chmod(0o666)
    func(path)


def link_or_copy(source: Path, destination: Path):
    if destination.exists():
        destination.chmod(0o666)
        destination.unlink()
    try: destination.hardlink_to(source)
    except OSError: shutil.copy2(source, destination)


def add_job(case: str, name: str, warmup: int, samples: int, threads: int):
    source = MODELS / case
    if not (source / "model.ms").is_file(): raise FileNotFoundError(source / "model.ms")
    destination = QUEUE / name; destination.mkdir(parents=True, exist_ok=True)
    for item in [source / "model.ms", source / "case.txt", source / "ref_output_0.bin", *sorted(source.glob("input_*.bin"))]:
        link_or_copy(item, destination / item.name)
    (destination / "job.json").write_text(json.dumps({
        "case_id": case, "warmup": warmup, "samples": samples, "threads": threads,
        "backend": "CPU", "online_selector": False,
    }, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", default="single_U50_pre")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--pair", action="store_true", help="cases must be A,B; create 3 ABBA rounds")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--tag", default="", help="optional safe prefix to preserve pair-specific results")
    args = parser.parse_args()
    if args.tag and (not args.tag.replace("_", "").replace("-", "").isalnum() or args.tag.startswith(("-", "_"))):
        raise SystemExit("--tag must be alphanumeric with optional internal '-' or '_'")
    prefix = f"{args.tag}_" if args.tag else ""
    if QUEUE.exists(): shutil.rmtree(QUEUE, onexc=remove_readonly)
    QUEUE.mkdir(parents=True)
    cases = args.cases.split(",")
    if args.smoke:
        for case in cases: add_job(case, prefix + "smoke_" + case, 0, 1, args.threads)
    elif args.pair:
        if len(cases) != 2: raise SystemExit("--pair requires exactly A,B")
        a, b = cases
        for round_id in range(1, args.rounds + 1):
            for position, case in enumerate((a, b, b, a)):
                add_job(case, f"{prefix}r{round_id}_{position}_{case}", args.warmup, args.samples, args.threads)
    else:
        for case in cases:
            for round_id in range(1, args.rounds + 1):
                add_job(case, f"{prefix}r{round_id}_{case}", args.warmup, args.samples, args.threads)
    print("Prepared", len(list(QUEUE.iterdir())), "CPU jobs")


if __name__ == "__main__": main()
