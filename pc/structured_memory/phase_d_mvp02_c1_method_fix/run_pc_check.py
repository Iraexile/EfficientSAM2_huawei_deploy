#!/usr/bin/env python3
"""Build the C.1 A-only runner with PC C++17 and execute correctness only."""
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
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def wsl(path: Path) -> str:
    value = str(path.resolve())
    return "/mnt/" + value[0].lower() + value[2:].replace("\\", "/")


def main() -> None:
    BUILD.mkdir(exist_ok=True)
    (RESULTS / "local/pc").mkdir(parents=True, exist_ok=True)
    executable = BUILD / "mvp02c1_pc_runner"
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
    log = "$ wsl.exe -e g++ " + " ".join(FLAGS) + " <two-cpp-sources> -o mvp02c1_pc_runner\n"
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
    valid = run.returncode == 0 and correctness.get("status") == "PASS"
    evidence = {
        "schema": "phase-d-mvp02-c1-pc-build/v1",
        "status": "PASS" if valid else "FAIL",
        "compiler": compiler_version,
        "actual_compile_driver": "wsl.exe -e g++",
        "flags": FLAGS,
        "fast_math": False,
        "lto_requested": any(flag.startswith("-flto") for flag in FLAGS),
        "observability": "volatile asm memory barrier after every layer/write iteration; four hashes outside timing",
        "performance_ranking": False,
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
