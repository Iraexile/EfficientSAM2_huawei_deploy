"""Create resumable Phase C serial C0/C1/C2 smoke, ABBA and memory suites."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODELS = ROOT / "artifacts/phase_c_models"
QUEUE = ROOT / "artifacts/phase_c_queue"
RESULTS = ROOT / "results/raw/phase_c/cpu"
CASES = ["bike_f07_o0", "blackswan_f25_o0", "dogsjump_f33_o2", "cows_f52_o0"]
MODES = ["C0", "C1", "C2"]


def remove_readonly(func, path, exc):
    Path(path).chmod(0o666)
    func(path)


def link(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def add_model(suite: Path, name: str, source: Path):
    if not (source / "model.ms").is_file():
        raise RuntimeError(f"Missing converted model: {source}")
    dest = suite / "models" / name
    dest.mkdir(parents=True, exist_ok=True)
    for path in source.iterdir():
        if path.is_file() and (path.name in {"model.ms", "case.txt"} or path.name.startswith(("input_", "ref_"))):
            link(path, dest / path.name)


def suite(name: str, warmup: int, formal: int) -> Path:
    root = QUEUE / name
    root.mkdir(parents=True, exist_ok=True)
    (root / "suite.txt").write_text("", encoding="utf-8")
    (root / "suite.json").write_text(json.dumps({
        "kind": "model", "warmup": warmup, "formal": formal, "threads": 4,
    }, indent=2) + "\n", encoding="utf-8")
    return root


def append(root: Path, line: str):
    with (root / "suite.txt").open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(line + "\n")


def prepare(group: str = "main", memory_suite: str = ""):
    if QUEUE.exists():
        shutil.rmtree(QUEUE, onexc=remove_readonly)
    QUEUE.mkdir(parents=True)
    created = []
    if group == "main":
        for case in CASES:
            name = f"smoke_{case}"
            current = suite(name, 0, 1)
            for mode in MODES:
                model = mode.lower()
                add_model(current, model, MODELS / case / mode)
                append(current, f"MODEL {model} models/{model}")
                append(current, f"JOB smoke 0 0 {model}")
            created.append(name)
        for case in CASES:
            name = f"abba_{case}"
            current = suite(name, 2, 10)
            for mode in MODES:
                model = mode.lower()
                add_model(current, model, MODELS / case / mode)
                append(current, f"MODEL {model} models/{model}")
            order = ["c0", "c1", "c2", "c2", "c1", "c0"]
            for round_id in range(1, 4):
                for position, model in enumerate(order):
                    append(current, f"JOB c0_c1_c2 {round_id} {position} {model}")
            created.append(name)
    elif group == "memory":
        if memory_suite not in [f"memory_{case}_{mode.lower()}" for case in CASES for mode in MODES]:
            raise ValueError(memory_suite)
        current = suite(memory_suite, 0, 1)
        parts = memory_suite.split("_")
        case, mode = "_".join(parts[1:-1]), parts[-1].upper()
        add_model(current, mode.lower(), MODELS / case / mode)
        append(current, f"MODEL {mode.lower()} models/{mode.lower()}")
        append(current, f"JOB memory 0 0 {mode.lower()}")
        created.append(memory_suite)
    else:
        raise ValueError(group)
    (QUEUE / "created.json").write_text(json.dumps({
        "status": "PASS", "created": created, "group": group,
        "order": ["C0", "C1", "C2", "C2", "C1", "C0"],
    }, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"suites": created}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", choices=["main", "memory"], default="main")
    parser.add_argument("--memory-suite", default="")
    args = parser.parse_args()
    prepare(args.group, args.memory_suite)
