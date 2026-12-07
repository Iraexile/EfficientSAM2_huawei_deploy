#!/usr/bin/env python3
"""Build the integrated runner with PC C++17 and execute correctness only."""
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
    ROOT / "mvp02c_runner.cpp",
    WORKTREE / "pc/structured_memory/v3_practical_u50/mvp02_a_cpp/block_memory.cpp",
    WORKTREE / "pc/structured_memory/phase_d_mvp02_b_smr_runner/benchmark_runner.cpp",
    WORKTREE / "pc/structured_memory/phase_d_mvp02_b_smr_runner/smr_variants.cpp",
    WORKTREE / "pc/structured_memory/phase_d_mvp01_b_selection_table/selection_table.cpp",
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def wsl(path: Path) -> str:
    value = str(path.resolve())
    return "/mnt/" + value[0].lower() + value[2:].replace("\\", "/")


def main() -> None:
    BUILD.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    executable = BUILD / "mvp02c_pc_runner"
    env = os.environ.copy()
    env["WSL_UTF8"] = "1"
    for key in list(env):
        if "proxy" in key.lower():
            env.pop(key, None)
    version = subprocess.run(["wsl.exe", "-e", "g++", "--version"], check=True, text=True,
                             encoding="utf-8", errors="replace", stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, env=env).stdout
    command = ["wsl.exe", "-e", "g++", *FLAGS, *(wsl(path) for path in SOURCES),
               "-o", wsl(executable)]
    build = subprocess.run(command, text=True, encoding="utf-8", errors="replace",
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
    log = "$ wsl.exe -e g++ " + " ".join(FLAGS) + " <five-cpp-sources> -o mvp02c_pc_runner\n"
    log += build.stdout + f"build_exit_code={build.returncode}\n"
    if build.returncode:
        (RESULTS / "pc_build_log.txt").write_text(log, encoding="utf-8", newline="\n")
        print(log)
        sys.exit(build.returncode)
    run = subprocess.run(["wsl.exe", "-e", wsl(executable), wsl(ROOT / ".assets"),
                          wsl(RESULTS / "local/pc"), "check"], text=True,
                         encoding="utf-8", errors="replace",
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
    log += run.stdout + f"run_exit_code={run.returncode}\n"
    (RESULTS / "pc_build_log.txt").write_text(log, encoding="utf-8", newline="\n")
    evidence = {
        "schema": "phase-d-mvp02-c-pc-build/v1",
        "status": "PASS" if run.returncode == 0 else "FAIL",
        "compiler": version.splitlines()[0],
        "flags": FLAGS,
        "fast_math": False,
        "performance_ranking": False,
        "sources": [{"path": str(path.relative_to(WORKTREE)).replace("\\", "/"),
                     "bytes": path.stat().st_size, "sha256": sha256(path)} for path in SOURCES],
        "executable_sha256": sha256(executable),
        "build_exit_code": build.returncode,
        "run_exit_code": run.returncode,
    }
    (RESULTS / "pc_build_evidence.json").write_text(
        json.dumps(evidence, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(run.stdout, end="")
    sys.exit(run.returncode)


if __name__ == "__main__":
    main()
