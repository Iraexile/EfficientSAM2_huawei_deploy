#!/usr/bin/env python3
"""Build and run MVP-02-B correctness and one-iteration runner smoke tests."""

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
REUSED = ROOT.parent / "phase_d_mvp01_b_selection_table"
BASELINE = "f90cda717d4eafdda9bf111e836a4f9cdbd51a59"
REUSED_COMMIT = "846fab162f5632016c646b2b8ecbf241394c8c8a"
TASK_ID = "urn:uuid:e34b4e8c-6824-425f-9ab8-8dce57f8bff5"
DEFINITION_SHA256 = "c4d17b195739c75cf2eb86775c91156aacbcc646e719fd78aa92b54ca0dcbdf2"
FLAGS = ["-std=c++17", "-O2", "-ffp-contract=off", "-Wall", "-Wextra", "-pedantic"]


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
        raise ValueError("cannot convert path to WSL form")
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
            raise FileNotFoundError("compiler not found")
        return [str(candidate), "c++"] if candidate.stem.lower() == "zig" else [str(candidate)]
    if os.environ.get("CXX"):
        return shlex.split(os.environ["CXX"])
    for name in ("c++", "g++", "clang++"):
        executable = shutil.which(name)
        if executable:
            return [executable]
    raise RuntimeError("no C++17 compiler; pass --cxx, set CXX, or use --wsl")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--models-dir", type=Path, required=True)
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
        "reused_mvp01_b_commit": REUSED_COMMIT,
        "task_id": TASK_ID,
        "definition_sha256": DEFINITION_SHA256,
        "source_case": "dog-agility F7; existing M2 diagnostic assets; no tensor payload included",
        "files": manifest,
    }
    write_json(RESULTS / "input_manifest.json", manifest_document)
    manifest_bytes = (RESULTS / "input_manifest.json").read_bytes()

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

    source_paths = [
        ROOT / "benchmark_variant.hpp",
        ROOT / "smr_variants.hpp",
        ROOT / "smr_variants.cpp",
        ROOT / "benchmark_runner.hpp",
        ROOT / "benchmark_runner.cpp",
        ROOT / "runner_main.cpp",
        ROOT / "test_smr_variants.cpp",
        ROOT / "run_pc_smoke.py",
        REUSED / "selection_table.hpp",
        REUSED / "selection_table.cpp",
    ]
    source_records = []
    for path in source_paths:
        label = str(path.relative_to(ROOT.parent)).replace("\\", "/")
        source_records.append({"path": label, "bytes": path.stat().st_size, "sha256": sha256(path)})
    write_json(RESULTS / "source_manifest.json", source_records)

    common = [ROOT / "smr_variants.cpp", REUSED / "selection_table.cpp",
              ROOT / "benchmark_runner.cpp"]
    programs = [("test_smr_variants", ROOT / "test_smr_variants.cpp"),
                ("smr_runner", ROOT / "runner_main.cpp")]
    build_records = []
    build_log = "$ <compiler> " + " ".join(FLAGS) + " <common-sources> <program-source>\n"
    for name, program_source in programs:
        suffix = "" if args.wsl or os.name != "nt" else ".exe"
        executable = BUILD / (name + suffix)
        sources = common + [program_source]
        if args.wsl:
            command_sources = [wsl_path(path) for path in sources]
            output_executable = wsl_path(executable)
        else:
            command_sources = [str(path) for path in sources]
            output_executable = str(executable)
        result = subprocess.run(compiler + FLAGS + command_sources + ["-o", output_executable],
                                cwd=ROOT, text=True, encoding="utf-8", errors="replace",
                                env=run_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        build_log += f"program={name}\n{result.stdout}build_exit_code={result.returncode}\n"
        build_records.append({"program": name, "exit_code": result.returncode})
        if result.returncode:
            build_log += f"compiler={version}\n"
            (RESULTS / "build_log.txt").write_text(build_log, encoding="utf-8", newline="\n")
            print(build_log, end="")
            return result.returncode
        build_records[-1]["executable_sha256"] = sha256(executable)
        build_records[-1]["executable_bytes"] = executable.stat().st_size
        if args.wsl:
            command = [compiler[0], "-e", wsl_path(executable), wsl_path(raw),
                       wsl_path(models), wsl_path(RESULTS)]
        else:
            command = [str(executable), str(raw), str(models), str(RESULTS)]
        run = subprocess.run(command, cwd=ROOT, text=True, encoding="utf-8", errors="replace",
                             env=run_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        stdout_name = "correctness_stdout.txt" if name == "test_smr_variants" else "runner_stdout.txt"
        (RESULTS / stdout_name).write_text(run.stdout, encoding="utf-8", newline="\n")
        print(run.stdout, end="")
        build_records[-1]["run_exit_code"] = run.returncode
    build_log += f"compiler={version}\n"
    (RESULTS / "build_log.txt").write_text(build_log, encoding="utf-8", newline="\n")

    combined = hashlib.sha256()
    combined.update((version + "\n" + " ".join(FLAGS) + "\n").encode("utf-8"))
    for record in source_records:
        combined.update((record["path"] + ":" + record["sha256"] + "\n").encode("utf-8"))
    for record in build_records:
        combined.update((record["program"] + ":" + record["executable_sha256"] + "\n").encode("utf-8"))
    build_document = {
        "compiler": version,
        "execution_environment": "WSL" if args.wsl else "host",
        "flags": FLAGS,
        "fast_math": False,
        "sources": source_records,
        "programs": build_records,
        "combined_build_sha256": combined.hexdigest(),
        "combined_build_hash_scope": "compiler, flags, ordered source hashes, ordered executable hashes",
    }
    write_json(RESULTS / "build_evidence.json", build_document)

    summaries = {}
    for name in ("correctness_summary.json", "runner_summary.json"):
        path = RESULTS / name
        summaries[name] = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {
            "status": "FAIL", "reason": "missing summary"}
    exit_codes_ok = all(record.get("run_exit_code") == 0 for record in build_records)
    summaries_ok = all(item.get("status") == "PASS" for item in summaries.values())
    evidence = {
        "schema": "phase-d-mvp02-b-pc-smoke-evidence/v1",
        "status": "PASS" if exit_codes_ok and summaries_ok else "FAIL",
        "baseline_commit": BASELINE,
        "reused_mvp01_b_commit": REUSED_COMMIT,
        "task_id": TASK_ID,
        "definition_sha256": DEFINITION_SHA256,
        "input_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "source_manifest_sha256": sha256(RESULTS / "source_manifest.json"),
        "build_evidence_sha256": sha256(RESULTS / "build_evidence.json"),
        "combined_build_sha256": combined.hexdigest(),
        "single_thread_native": True,
        "performance_ranking": False,
        "device_operations": False,
        "asset_regeneration": False,
        "formal_inference_entry_modified": False,
        "programs": build_records,
        "summaries": summaries,
    }
    write_json(RESULTS / "smoke_evidence.json", evidence)
    return 0 if evidence["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
