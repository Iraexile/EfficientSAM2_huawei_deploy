#!/usr/bin/env python3
"""Build the C.2 correctness-only A runner and execute the PC precheck."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
WORKTREE = ROOT.parents[2]
BUILD = ROOT / ".build"
RESULTS = ROOT / "results"
FLAGS = ["-std=c++17", "-O2", "-ffp-contract=off", "-Wall", "-Wextra", "-pedantic"]
SOURCES = [
    ROOT / "mvp02c2_correctness.cpp",
    WORKTREE / "pc/structured_memory/v3_practical_u50/mvp02_a_cpp/block_memory.cpp",
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def wsl(path: Path) -> str:
    value = str(path.resolve())
    return "/mnt/" + value[0].lower() + value[2:].replace("\\", "/")


def comparisons_valid(correctness: dict) -> bool:
    if correctness.get("status") != "PASS" or correctness.get("comparison_primitive") != "std::memcmp":
        return False
    if correctness.get("performance_executed") is not False or correctness.get("abba_executed") is not False:
        return False
    layers = correctness.get("layers", [])
    if len(layers) != 4:
        return False
    for layer in layers:
        for name in ("a0_a1_strict", "a1_gather_plus_strict_vs_fixed_read_a1"):
            group = layer.get(name, {})
            for tensor, expected_bytes in (("features", 524288), ("original_ids", 8192)):
                item = group.get(tensor, {})
                if item.get("bytes") != expected_bytes or item.get("memcmp_equal") is not True:
                    return False
                if item.get("mismatch_count") != 0 or item.get("first_mismatch_byte") is not None:
                    return False
    totals = correctness.get("primary_comparison_totals", {})
    return totals.get("combined_feature_bytes") == 4194304 and \
        totals.get("combined_original_id_bytes") == 65536 and totals.get("mismatch_count") == 0


def main() -> None:
    BUILD.mkdir(exist_ok=True)
    (RESULTS / "local/pc").mkdir(parents=True, exist_ok=True)
    executable = BUILD / "mvp02c2_pc_correctness"
    env = os.environ.copy()
    env["WSL_UTF8"] = "1"
    for key in list(env):
        if "proxy" in key.lower():
            env.pop(key, None)
    version = subprocess.run(["wsl.exe", "-e", "g++", "--version"], check=True, text=True,
                             encoding="utf-8", errors="replace", stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, env=env).stdout
    compiler_lines = [line for line in version.splitlines() if line.startswith("g++ ")]
    if len(compiler_lines) != 1:
        raise RuntimeError("cannot identify PC compiler version line")
    compiler_version = compiler_lines[0]
    command = ["wsl.exe", "-e", "g++", *FLAGS, *(wsl(path) for path in SOURCES),
               "-o", wsl(executable)]
    build = subprocess.run(command, text=True, encoding="utf-8", errors="replace",
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
    log = "$ wsl.exe -e g++ " + " ".join(FLAGS) + " <two-cpp-sources> -o mvp02c2_pc_correctness\n"
    log += build.stdout + f"build_exit_code={build.returncode}\n"
    if build.returncode:
        (RESULTS / "pc_build_log.txt").write_text(log, encoding="utf-8", newline="\n")
        print(log)
        sys.exit(build.returncode)
    run = subprocess.run(["wsl.exe", "-e", wsl(executable), wsl(ROOT / ".assets"),
                          wsl(RESULTS / "local/pc"), "check"], text=True,
                         encoding="utf-8", errors="replace", stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, env=env)
    log += run.stdout + f"run_exit_code={run.returncode}\n"
    (RESULTS / "pc_build_log.txt").write_text(log, encoding="utf-8", newline="\n")
    correctness_path = RESULTS / "local/pc/correctness.json"
    correctness = json.loads(correctness_path.read_text(encoding="utf-8")) if correctness_path.exists() else {}
    valid = run.returncode == 0 and comparisons_valid(correctness)
    evidence = {
        "schema": "phase-d-mvp02-c2-pc-build/v1",
        "status": "PASS" if valid else "FAIL",
        "compiler": compiler_version,
        "actual_compile_driver": "wsl.exe -e g++",
        "flags": FLAGS,
        "fast_math": False,
        "lto_requested": any(flag.startswith("-flto") for flag in FLAGS),
        "comparison_primitive": "std::memcmp",
        "performance_ranking": False,
        "abba_executed": False,
        "sources": [{"path": str(path.relative_to(WORKTREE)).replace("\\", "/"),
                     "bytes": path.stat().st_size, "sha256": sha256(path)} for path in SOURCES],
        "executable_sha256": sha256(executable),
        "correctness_sha256": sha256(correctness_path) if correctness_path.exists() else None,
        "build_exit_code": build.returncode,
        "run_exit_code": run.returncode,
        "b_compiled_or_executed": False,
    }
    (RESULTS / "pc_build_evidence.json").write_text(
        json.dumps(evidence, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(run.stdout, end="")
    sys.exit(0 if valid else 1)


if __name__ == "__main__":
    main()
