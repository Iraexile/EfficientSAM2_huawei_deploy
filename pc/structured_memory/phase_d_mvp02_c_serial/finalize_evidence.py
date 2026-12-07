#!/usr/bin/env python3
"""Finalize sanitized source/build/environment evidence after report generation."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORKTREE = ROOT.parents[2]
RESULTS = ROOT / "results"
A_DIR = WORKTREE / "pc/structured_memory/v3_practical_u50/mvp02_a_cpp"
B_DIR = WORKTREE / "pc/structured_memory/phase_d_mvp02_b_smr_runner"
B1_DIR = WORKTREE / "pc/structured_memory/phase_d_mvp01_b_selection_table"
HAP = WORKTREE / "entry/build/default/outputs/default/entry-default-signed.hap"
SO = WORKTREE / "entry/build/default/intermediates/cmake/default/obj/arm64-v8a/libmvp02c_serial_probe.so"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def record(path: Path):
    return {"path": str(path.relative_to(WORKTREE)).replace("\\", "/"),
            "bytes": path.stat().st_size, "sha256": sha256(path)}


def main():
    fixed = [A_DIR / name for name in ("block_memory.h", "block_memory.cpp", "test_block_memory.cpp",
                                      "run_pc_validation.py", "README.md", "REPORT.md", "validation.json")]
    fixed += [B_DIR / name for name in ("benchmark_variant.hpp", "benchmark_runner.hpp",
                                       "benchmark_runner.cpp", "smr_variants.hpp", "smr_variants.cpp",
                                       "runner_main.cpp", "test_smr_variants.cpp", "run_pc_smoke.py",
                                       "MVP02_B_OFFLINE_REPORT.md", "BENCHMARK_INTERFACE.md")]
    fixed += [B1_DIR / "selection_table.hpp", B1_DIR / "selection_table.cpp"]
    integration = []
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file() or any(part in {".build", ".assets", "results", "__pycache__"}
                                    for part in path.relative_to(ROOT).parts):
            continue
        if path.name == "source_manifest.json":
            continue
        integration.append(path)
    if sha256(A_DIR / "REPORT.md") != "7520161ab362939e3f5687a031c390b24d86c50f48248db0c2c5f8e496ff5001":
        raise RuntimeError("fixed A report identity changed")
    if sha256(B_DIR / "MVP02_B_OFFLINE_REPORT.md") != "9cdb662af0bd60723d1a8af0e1e866e7a8db089b7c642feb83f9241f1799733f":
        raise RuntimeError("fixed B report identity changed")
    source_doc = {
        "schema": "phase-d-mvp02-c-source-manifest/v1",
        "a_commit": "a3f741cf1b903a383fb35b832ddfdb3e5c8abd80",
        "b_commit": "e153320130240282d46ab741c92f9b5805c1d35b",
        "fixed_files_unchanged": True,
        "fixed_files": [record(path) for path in fixed],
        "integration_files": [record(path) for path in integration],
    }
    (RESULTS / "source_manifest.json").write_text(json.dumps(source_doc, indent=2) + "\n",
                                                    encoding="utf-8", newline="\n")
    if not HAP.is_file() or not SO.is_file():
        raise RuntimeError("local signed build evidence missing")
    combined = hashlib.sha256()
    combined.update(b"OHOS clang 15.0.4\n-std=gnu++17 -O2 -ffp-contract=off\n")
    for item in source_doc["fixed_files"] + source_doc["integration_files"]:
        combined.update((item["path"] + ":" + item["sha256"] + "\n").encode("utf-8"))
    combined.update(("libmvp02c_serial_probe.so:" + sha256(SO) + "\n").encode("utf-8"))
    build = {
        "schema": "phase-d-mvp02-c-build/v1",
        "compiler": "OHOS (dev) clang version 15.0.4 (llvm-project 00dcd9ccdb860908f60ff11b32239084b0908a08)",
        "target": "aarch64-linux-ohos",
        "language": "C++17; DevEco CMake emits -std=gnu++17",
        "effective_target_flags_tail": ["-std=gnu++17", "-fPIC", "-O2", "-ffp-contract=off",
                                         "-Wall", "-Wextra", "-pedantic"],
        "effective_optimization": "target-specific -O2 appears after host default -O0",
        "fast_math": False,
        "single_thread_native": True,
        "clock": "std::chrono::steady_clock",
        "pc_flags": ["-std=c++17", "-O2", "-ffp-contract=off", "-Wall", "-Wextra", "-pedantic"],
        "signed_hap": {"bytes": HAP.stat().st_size, "sha256": sha256(HAP)},
        "arm64_probe": {"bytes": SO.stat().st_size, "sha256": sha256(SO)},
        "combined_build_sha256": combined.hexdigest(),
        "combined_hash_scope": "compiler, effective language/optimization, ordered source hashes, ARM64 probe hash",
        "signing_material_published": False,
        "binary_published": False,
    }
    (RESULTS / "build_evidence.json").write_text(json.dumps(build, indent=2) + "\n",
                                                   encoding="utf-8", newline="\n")
    environment = {
        "schema": "phase-d-mvp02-c-device-environment/v1",
        "requested_device": "HUAWEI Mate 80",
        "public_model": "VYG-AL00",
        "os": "OpenHarmony-7.0.0.111",
        "architecture": "aarch64",
        "hdc_target_count": 1,
        "device_serial_published": False,
        "execution": "signed Mvp02CSerialAbility; native single thread; same application task per pair",
        "execution_order": ["A0_A1", "A0_A2", "B0_B1", "B0_B2"],
        "temperature": "NOT AVAILABLE: Permission denied",
        "cpu_frequency": "NOT AVAILABLE: Permission denied",
        "frequency_locked": False,
        "standalone_tmp_execution": "NOT AVAILABLE: Permission denied; signed application route used",
        "raw_device_log_published": False,
        "native_log_sha256": sha256(RESULTS / "local/device/native.log"),
        "logical_capacity_not_rss": True,
        "model_inference": False,
        "gpu_npu": False,
    }
    (RESULTS / "device_environment.json").write_text(json.dumps(environment, indent=2) + "\n",
                                                       encoding="utf-8", newline="\n")
    index = {
        "schema": "phase-d-mvp02-c-evidence-index/v1",
        "task_id": "urn:uuid:9d07a23e-e70a-45e9-8493-c1d7e2d85bd5",
        "definition_sha256": "fb401c40251582e8624a24c2b022840bebbe02da661076e009a8cca09ef31cd9",
        "protocol_sha256": sha256(ROOT / "PROTOCOL.md"),
        "report_sha256": sha256(ROOT / "MVP02_C_SERIAL_REPORT.md"),
        "reproduction_sha256": sha256(ROOT / "REPRODUCTION.md"),
        "input_manifest_sha256": sha256(RESULTS / "input_manifest.json"),
        "source_manifest_sha256": sha256(RESULTS / "source_manifest.json"),
        "build_evidence_sha256": sha256(RESULTS / "build_evidence.json"),
        "device_environment_sha256": sha256(RESULTS / "device_environment.json"),
        "statistics_sha256": sha256(RESULTS / "device/statistics.json"),
        "ordinary_artifact_only": True,
        "formal_state_changed": False,
    }
    (RESULTS / "evidence_index.json").write_text(json.dumps(index, indent=2) + "\n",
                                                   encoding="utf-8", newline="\n")
    print("MVP02C_EVIDENCE_PASS fixed_files=" + str(len(fixed)) +
          " integration_files=" + str(len(integration)))


if __name__ == "__main__":
    main()
