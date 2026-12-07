#!/usr/bin/env python3
"""Finalize sanitized C.1 source, actual build, environment and evidence hashes."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess

ROOT = Path(__file__).resolve().parent
WORKTREE = ROOT.parents[2]
RESULTS = ROOT / "results"
A_DIR = WORKTREE / "pc/structured_memory/v3_practical_u50/mvp02_a_cpp"
A_COMMIT = "a3f741cf1b903a383fb35b832ddfdb3e5c8abd80"
ORIGINAL_COMMIT = "f67d650cbd83ff48d3208addb0b8e7aeaacb131d"
REVIEW_COMMIT = "09cb7732a00633123aad8fae1af8c62be5105871"
HAP = WORKTREE / "entry/build/default/outputs/default/entry-default-signed.hap"
SO = WORKTREE / "entry/build/default/intermediates/cmake/default/obj/arm64-v8a/libmvp02c_serial_probe.so"
COMMANDS = WORKTREE / "entry/.cxx/default/default/debug/arm64-v8a/compile_commands.json"
HDC = Path("D:/DevEco Studio/sdk/default/openharmony/toolchains/hdc.exe")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def record(path: Path):
    return {"path": str(path.relative_to(WORKTREE)).replace("\\", "/"),
            "bytes": path.stat().st_size, "sha256": sha256(path)}


def target_flags(command: str) -> str:
    marker = "-fdata-sections"
    if marker not in command or " -o " not in command:
        raise RuntimeError("cannot extract actual target flags")
    return (marker + command.split(marker, 1)[1]).split(" -o ", 1)[0].strip()


def main():
    fixed = [A_DIR / name for name in ("block_memory.h", "block_memory.cpp", "test_block_memory.cpp",
                                      "run_pc_validation.py", "README.md", "REPORT.md", "validation.json")]
    for path in fixed:
        relative = str(path.relative_to(WORKTREE)).replace("\\", "/")
        original = subprocess.check_output(["git", "show", f"{A_COMMIT}:{relative}"], cwd=WORKTREE)
        if original != path.read_bytes():
            raise RuntimeError(f"fixed A file changed: {relative}")
    original_report = WORKTREE / "pc/structured_memory/phase_d_mvp02_c_serial/MVP02_C_SERIAL_REPORT.md"
    review_report = WORKTREE / "pc/structured_memory/phase_d_mvp02_c_review/INDEPENDENT_REVIEW.md"
    if sha256(original_report) != "b9ed7306ae588a3895c24b32cb803ac781f4bdde76b2a140a6b915be8627f11a":
        raise RuntimeError("original report identity changed")
    if sha256(review_report) != "4d965666fbac842aea2819e7947876e7380e23f2375fff1931259d800f379bf0":
        raise RuntimeError("review report identity changed")

    integration = []
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file() or any(part in {".build", ".assets", "results", "__pycache__"}
                                    for part in path.relative_to(ROOT).parts):
            continue
        integration.append(path)
    source_doc = {
        "schema": "phase-d-mvp02-c1-source-manifest/v1",
        "original_experiment_commit": ORIGINAL_COMMIT,
        "review_commit": REVIEW_COMMIT,
        "a_commit": A_COMMIT,
        "original_report_sha256": sha256(original_report),
        "review_report_sha256": sha256(review_report),
        "fixed_files_unchanged": True,
        "fixed_files": [record(path) for path in fixed],
        "integration_files": [record(path) for path in integration],
        "original_results_overwritten": False,
        "b_source_or_algorithm_modified": False,
    }
    (RESULTS / "source_manifest.json").write_text(json.dumps(source_doc, indent=2) + "\n",
                                                    encoding="utf-8", newline="\n")

    commands = json.loads(COMMANDS.read_text(encoding="utf-8"))
    selected = [item for item in commands if "mvp02c" in item.get("file", "").lower()
                or "block_memory.cpp" in item.get("file", "")]
    if len(selected) != 2:
        raise RuntimeError("expected two actual ARM64 C.1 compile commands")
    (RESULTS / "local/arm64_compile_commands.json").write_text(
        json.dumps(selected, indent=2) + "\n", encoding="utf-8", newline="\n")
    flags = [target_flags(item.get("command", "")) for item in selected]
    if any("-ffast-math" in item.get("command", "") or "-flto" in item.get("command", "")
           for item in selected):
        raise RuntimeError("unexpected fast-math or LTO")
    if any("-O0" not in flag or "-O2" not in flag or flag.index("-O2") < flag.index("-O0")
           for flag in flags):
        raise RuntimeError("effective optimization order mismatch")
    first_command = selected[0].get("command", "")
    match = re.match(r'"([^\"]*clang\+\+\.exe)"', first_command)
    if not match:
        raise RuntimeError("compiler path not found in actual command")
    version = subprocess.check_output([match.group(1), "--version"], text=True,
                                      stderr=subprocess.STDOUT).splitlines()[0]
    if not HAP.is_file() or not SO.is_file():
        raise RuntimeError("local signed build evidence missing")
    combined = hashlib.sha256()
    combined.update((version + "\n" + "\n".join(flags) + "\n").encode("utf-8"))
    for item in source_doc["fixed_files"] + source_doc["integration_files"]:
        combined.update((item["path"] + ":" + item["sha256"] + "\n").encode("utf-8"))
    combined.update(("libmvp02c_serial_probe.so:" + sha256(SO) + "\n").encode("utf-8"))
    build = {
        "schema": "phase-d-mvp02-c1-build/v1",
        "compiler": version,
        "target": "aarch64-linux-ohos",
        "language": "C++17; actual DevEco command uses -std=gnu++17",
        "actual_compile_units": 2,
        "actual_target_flags_by_unit": flags,
        "actual_compile_commands_private_copy": "results/local/arm64_compile_commands.json",
        "effective_optimization": "target-specific -O2 appears after host default -O0",
        "fast_math": False,
        "lto": False,
        "single_thread_native": True,
        "clock": "std::chrono::steady_clock",
        "observability": "volatile asm memory barrier per layer/write iteration; four hashes outside timing",
        "pc_flags": ["-std=c++17", "-O2", "-ffp-contract=off", "-Wall", "-Wextra", "-pedantic"],
        "signed_hap": {"bytes": HAP.stat().st_size, "sha256": sha256(HAP)},
        "arm64_probe": {"bytes": SO.stat().st_size, "sha256": sha256(SO)},
        "combined_build_sha256": combined.hexdigest(),
        "combined_hash_scope": "actual compiler/version/flags, ordered source hashes, ARM64 probe hash",
        "signing_material_published": False,
        "binary_published": False,
        "raw_build_log_published": False,
    }
    (RESULTS / "build_evidence.json").write_text(json.dumps(build, indent=2) + "\n",
                                                   encoding="utf-8", newline="\n")

    pc_correctness = RESULTS / "local/pc/correctness.json"
    device_correctness = RESULTS / "local/device/correctness.json"
    if sha256(pc_correctness) != sha256(device_correctness):
        raise RuntimeError("PC/device correctness evidence differs")
    shutil.copyfile(pc_correctness, RESULTS / "pc_correctness.json")
    probe = (RESULTS / "local/device_environment_probe.txt").read_text(encoding="utf-8").splitlines()
    targets = subprocess.check_output([str(HDC), "list targets"], text=True).splitlines()
    target_count = len([line for line in targets if line.strip() and line.strip() != "[Empty]"])
    environment = {
        "schema": "phase-d-mvp02-c1-device-environment/v1",
        "requested_device": "HUAWEI Mate 80",
        "public_model": probe[0].strip(),
        "os": probe[1].strip(),
        "architecture": probe[2].strip(),
        "hdc_target_count_at_final_check": target_count,
        "device_serial_published": False,
        "execution": "signed Mvp02CSerialAbility; native single thread; same application task per pair",
        "execution_order": ["A0_A1", "A0_A2"],
        "temperature": "NOT AVAILABLE: Permission denied",
        "cpu_frequency": "NOT AVAILABLE: Permission denied",
        "frequency_locked": False,
        "standalone_tmp_execution": "NOT AVAILABLE: Permission denied; signed application route used",
        "raw_device_log_published": False,
        "native_log_sha256": sha256(RESULTS / "local/device/native.log"),
        "logical_capacity_not_rss": True,
        "b_retested": False,
        "model_inference": False,
        "gpu_npu": False,
        "app_adapter_restored": True,
    }
    (RESULTS / "device_environment.json").write_text(json.dumps(environment, indent=2) + "\n",
                                                       encoding="utf-8", newline="\n")
    index = {
        "schema": "phase-d-mvp02-c1-evidence-index/v1",
        "task_id": "urn:uuid:9d07a23e-e70a-45e9-8493-c1d7e2d85bd5",
        "definition_sha256": "fb401c40251582e8624a24c2b022840bebbe02da661076e009a8cca09ef31cd9",
        "original_experiment_commit": ORIGINAL_COMMIT,
        "review_commit": REVIEW_COMMIT,
        "protocol_sha256": sha256(ROOT / "PROTOCOL.md"),
        "runner_diff_sha256": sha256(ROOT / "RUNNER_FIX.diff"),
        "report_sha256": sha256(ROOT / "MVP02_C1_METHOD_FIX_REPORT.md"),
        "reproduction_sha256": sha256(ROOT / "REPRODUCTION.md"),
        "input_manifest_sha256": sha256(RESULTS / "input_manifest.json"),
        "source_manifest_sha256": sha256(RESULTS / "source_manifest.json"),
        "pc_build_evidence_sha256": sha256(RESULTS / "pc_build_evidence.json"),
        "pc_correctness_sha256": sha256(RESULTS / "pc_correctness.json"),
        "build_evidence_sha256": sha256(RESULTS / "build_evidence.json"),
        "device_environment_sha256": sha256(RESULTS / "device_environment.json"),
        "device_correctness_sha256": sha256(RESULTS / "device/correctness.json"),
        "statistics_sha256": sha256(RESULTS / "device/statistics.json"),
        "original_results_overwritten": False,
        "ordinary_artifact_only": True,
        "formal_state_changed": False,
    }
    (RESULTS / "evidence_index.json").write_text(json.dumps(index, indent=2) + "\n",
                                                   encoding="utf-8", newline="\n")
    print(f"MVP02C1_EVIDENCE_PASS fixed_files={len(fixed)} integration_files={len(integration)}")


if __name__ == "__main__":
    main()
