#!/usr/bin/env python3
"""Build and run the MVP-01-B PC bitwise test; record hashes, not tensor data."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
BUILD = ROOT / ".build"
BASELINE = "f90cda717d4eafdda9bf111e836a4f9cdbd51a59"
TASK_ID = "urn:uuid:3f23c4ad-57f8-46c2-9c52-31698eec0178"
DEFINITION_SHA256 = "a9a698d5e165ebbcdd49ca4b3481e911cc0c1e35f2a090a6ae2996b7c8569094"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def input_files(raw, models):
    files = [(raw / f"diag_F{frame:02d}_memory_bank.bin", f"raw/diag_F{frame:02d}_memory_bank.bin")
             for frame in range(7)]
    files += [(raw / f"diag_F{frame:02d}_smr_token_ids{layer}.bin",
               f"raw/diag_F{frame:02d}_smr_token_ids{layer}.bin")
              for frame in range(2, 7) for layer in range(4)]
    files += [
        (models / "maskmem_pos_enc.bin", "models/maskmem_pos_enc.bin"),
        (models / "const_maskmem_tpos_enc.bin", "models/const_maskmem_tpos_enc.bin"),
    ]
    return files


def wsl_path(path):
    value = str(path.resolve())
    if len(value) < 3 or value[1] != ":":
        raise ValueError(f"cannot convert to a WSL path: {value}")
    return "/mnt/" + value[0].lower() + value[2:].replace("\\", "/")


def find_compiler(explicit, use_wsl):
    if use_wsl:
        if explicit:
            raise ValueError("--wsl and --cxx are mutually exclusive")
        executable = shutil.which("wsl.exe") or shutil.which("wsl")
        if not executable:
            raise RuntimeError("WSL requested but not found")
        return [executable, "-e", "g++"]
    if explicit:
        candidate = Path(explicit).resolve()
        if not candidate.is_file():
            raise FileNotFoundError(f"compiler not found: {candidate}")
        return [str(candidate), "c++"] if candidate.stem.lower() == "zig" else [str(candidate)]
    if os.environ.get("CXX"):
        return shlex.split(os.environ["CXX"])
    for name in ("c++", "g++", "clang++"):
        executable = shutil.which(name)
        if executable:
            return [executable]
    worktree = ROOT.parents[2]
    zig = worktree / ".tools" / "ziglang" / "ziglang" / ("zig.exe" if os.name == "nt" else "zig")
    if zig.is_file():
        return [str(zig), "c++"]
    raise RuntimeError("no C++17 compiler; pass --cxx /path/to/clang++, set CXX, or use --wsl")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, required=True,
                        help="existing video_c2_dogagility_m2 raw diagnostic directory")
    parser.add_argument("--models-dir", type=Path, required=True,
                        help="matching M2 bundle models directory")
    parser.add_argument("--cxx", help="optional C++ compiler or Zig executable")
    parser.add_argument("--wsl", action="store_true", help="build and run with WSL g++")
    args = parser.parse_args()
    raw = args.raw_dir.resolve()
    models = args.models_dir.resolve()
    RESULTS.mkdir(exist_ok=True)
    BUILD.mkdir(exist_ok=True)

    manifest = []
    for path, label in input_files(raw, models):
        if not path.is_file():
            raise FileNotFoundError(f"missing required input: {label}")
        manifest.append({"path": label, "bytes": path.stat().st_size, "sha256": sha256(path)})
    if len(manifest) != 29:
        raise AssertionError("input manifest cardinality")
    manifest_document = {
        "baseline_commit": BASELINE,
        "task_id": TASK_ID,
        "definition_sha256": DEFINITION_SHA256,
        "source_case": "dog-agility F7; M2 diagnostic assets; no tensor payload included",
        "files": manifest,
    }
    manifest_bytes = (json.dumps(manifest_document, indent=2, ensure_ascii=False) + "\n").encode()
    (RESULTS / "input_manifest.json").write_bytes(manifest_bytes)

    compiler = find_compiler(args.cxx, args.wsl)
    run_env = os.environ.copy()
    if args.wsl:
        run_env["WSL_UTF8"] = "1"
        for proxy_name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY",
                           "http_proxy", "https_proxy", "all_proxy"):
            run_env.pop(proxy_name, None)
    version_output = subprocess.run(
        compiler + ["--version"], check=True, text=True, encoding="utf-8",
        errors="replace", env=run_env, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT).stdout
    version_lines = version_output.splitlines()
    version = next((line for line in version_lines
                    if any(name in line.lower() for name in ("g++", "gcc", "clang", "zig"))),
                   version_lines[-1])
    executable = BUILD / ("test_selection_table" if args.wsl or os.name != "nt"
                          else "test_selection_table.exe")
    sources = [ROOT / "selection_table.cpp", ROOT / "test_selection_table.cpp"]
    if args.wsl:
        sources = [wsl_path(path) for path in sources]
        output_executable = wsl_path(executable)
    else:
        sources = [str(path) for path in sources]
        output_executable = str(executable)
    compile_command = compiler + [
        "-std=c++17", "-O2", "-ffp-contract=off", "-Wall", "-Wextra", "-pedantic",
        *sources, "-o", output_executable,
    ]
    compile_result = subprocess.run(compile_command, cwd=ROOT, text=True,
                                    encoding="utf-8", errors="replace", env=run_env,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    build_log = "$ <compiler> -std=c++17 -O2 -ffp-contract=off -Wall -Wextra -pedantic <sources>\n"
    build_log += compile_result.stdout
    build_log += f"build_exit_code={compile_result.returncode}\ncompiler={version}\n"
    (RESULTS / "build_log.txt").write_text(build_log, encoding="utf-8", newline="\n")
    if compile_result.returncode:
        print(build_log, end="")
        return compile_result.returncode

    if args.wsl:
        test_command = [compiler[0], "-e", wsl_path(executable), wsl_path(raw),
                        wsl_path(models), wsl_path(RESULTS)]
    else:
        test_command = [str(executable), str(raw), str(models), str(RESULTS)]
    test = subprocess.run(test_command, cwd=ROOT, text=True, encoding="utf-8",
                          errors="replace", env=run_env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT)
    (RESULTS / "test_stdout.txt").write_text(test.stdout, encoding="utf-8", newline="\n")
    print(test.stdout, end="")
    summary_path = RESULTS / "test_summary.json"
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    else:
        summary = {"status": "FAIL", "reason": "test executable produced no summary"}
    evidence = {
        "schema": "phase-d-mvp01-b-pc-test-evidence/v1",
        "baseline_commit": BASELINE,
        "task_id": TASK_ID,
        "definition_sha256": DEFINITION_SHA256,
        "compiler": version,
        "execution_environment": "WSL" if args.wsl else "host",
        "optimization": "-O2; FP contraction disabled; no fast-math",
        "comparison": "raw FP32 bytes via memcmp; no numerical tolerance",
        "input_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "build_exit_code": compile_result.returncode,
        "test_exit_code": test.returncode,
        "summary": summary,
    }
    (RESULTS / "test_evidence.json").write_text(
        json.dumps(evidence, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8", newline="\n")
    return test.returncode


if __name__ == "__main__":
    sys.exit(main())
