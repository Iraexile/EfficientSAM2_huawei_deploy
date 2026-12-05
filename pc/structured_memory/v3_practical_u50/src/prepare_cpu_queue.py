"""Create deterministic MVP05 CPU smoke/ABBA queues from real replay graphs."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODELS = ROOT / "artifacts/models"
QUEUE = ROOT / "artifacts/cpu_queue"


def remove_readonly(func, path, exc):
    Path(path).chmod(0o666)
    func(path)


def link_or_copy(source: Path, destination: Path):
    if destination.exists():
        destination.chmod(0o666)
        destination.unlink()
    try:
        destination.hardlink_to(source)
    except OSError:
        shutil.copy2(source, destination)


def add_job(spec: str, name: str, warmup: int, samples: int, threads: int):
    case_id, mode = spec.rsplit("/", 1)
    if mode not in {"A0", "A1", "A2", "A3"}:
        raise ValueError(f"Invalid mode: {spec}")
    source = MODELS / case_id / mode
    if not (source / "model.ms").is_file():
        raise FileNotFoundError(source / "model.ms")
    destination = QUEUE / name
    destination.mkdir(parents=True, exist_ok=True)
    items = [source / "model.ms", source / "case.txt", source / "ref_output_0.bin",
             *sorted(source.glob("input_*.bin"))]
    if mode == "A3":
        alternate = sorted(source.glob("alternate_input_*.bin"))
        if len(alternate) != len(list(source.glob("input_*.bin"))) or not (source / "alternate_ref_output_0.bin").is_file():
            raise FileNotFoundError(f"Incomplete dynamic-ID inputs: {source}")
        items += [*alternate, source / "alternate_ref_output_0.bin"]
    for item in items:
        link_or_copy(item, destination / item.name)
    (destination / "job.json").write_text(json.dumps({
        "case_id": f"{case_id}__{mode}", "source_case": case_id, "mode": mode,
        "warmup": warmup, "samples": samples, "threads": threads,
        "backend": "CPU", "precision": "FP32", "online_selector": False,
    }, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", required=True, help="comma-separated case/A0..A3")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--pair", action="store_true", help="exactly A,B; create three ABBA rounds")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    if args.smoke == args.pair:
        raise SystemExit("Choose exactly one of --smoke and --pair")
    if args.tag and (not args.tag.replace("_", "").replace("-", "").isalnum() or args.tag.startswith(("-", "_"))):
        raise SystemExit("Invalid --tag")
    prefix = f"{args.tag}_" if args.tag else ""
    if QUEUE.exists():
        shutil.rmtree(QUEUE, onexc=remove_readonly)
    QUEUE.mkdir(parents=True)
    cases = args.cases.split(",")
    if args.smoke:
        for spec in cases:
            add_job(spec, prefix + "smoke_" + spec.replace("/", "__"), 0, 1, args.threads)
    else:
        if len(cases) != 2:
            raise SystemExit("--pair requires exactly A,B")
        a, b = cases
        for round_id in range(1, args.rounds + 1):
            for position, spec in enumerate((a, b, b, a)):
                add_job(spec, f"{prefix}r{round_id}_{position}_{spec.replace('/', '__')}", args.warmup, args.samples, args.threads)
    print("Prepared", len(list(QUEUE.iterdir())), "MVP05 CPU jobs")


if __name__ == "__main__":
    main()
