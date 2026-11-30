#!/usr/bin/env python3
"""Offline validation for the two approved Phase 3 correctness smokes.

This script reads frozen device outputs only. It does not execute device work and
never computes or reports a speedup.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import shutil
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parents[3]
RUN = ROOT / "device_results" / "phase3_smoke_20261127"
MODELS = ROOT / "device_models"
ATOL = RTOL = 1e-4
NQ = 4096
DIM = 256
ELEMENTS = NQ * DIM
CASES = {
    "dynamic_topk_f007_l0": {"nk_prime": 9240, "mask": "Top-K", "frame": 7, "layer": 0},
    "dynamic_mtp_f007_l1": {"nk_prime": 14767, "mask": "MTP", "frame": 7, "layer": 1},
}
VARIANTS = ("baseline", "flash")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def rel(path: Path) -> str:
    return path.resolve().relative_to(WORKSPACE).as_posix()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames and len(reader.fieldnames) == len(set(reader.fieldnames)), path
        rows = list(reader)
    assert rows, f"empty CSV: {path}"
    for line, row in enumerate(rows, 2):
        assert None not in row and all(value is not None for value in row.values()), f"bad CSV row {path}:{line}"
        assert len(row) == len(reader.fieldnames), f"column mismatch {path}:{line}"
    return rows


def compare(gpu_path: Path, ref_path: Path) -> dict[str, object]:
    gpu = np.fromfile(gpu_path, dtype="<f4")
    ref = np.fromfile(ref_path, dtype="<f4")
    assert gpu.size == ref.size == ELEMENTS, (gpu_path, gpu.size, ref.size)
    finite = np.isfinite(gpu) & np.isfinite(ref)
    nonfinite = int((~finite).sum())
    safe_gpu = np.where(finite, gpu, 0).astype(np.float64)
    safe_ref = np.where(finite, ref, 0).astype(np.float64)
    delta = np.abs(safe_gpu - safe_ref)
    tolerance = ATOL + RTOL * np.abs(safe_ref)
    violation_mask = (delta > tolerance) | ~finite
    violations = int(violation_mask.sum())
    maxabs_index = int(np.argmax(delta))
    maxabs = float(delta[maxabs_index])
    maxrel = float(np.max(delta / np.maximum(np.abs(safe_ref), 1e-12)))
    relative_l2 = float(np.sqrt(np.sum(delta**2) / max(float(np.sum(safe_ref**2)), 1e-30)))
    rmse = float(np.sqrt(np.sum(delta**2) / ELEMENTS))
    result: dict[str, object] = {
        "elements": ELEMENTS,
        "shape": "[4096,256]",
        "dtype": "float32",
        "atol": ATOL,
        "rtol": RTOL,
        "maxabs": maxabs,
        "maxabs_index": maxabs_index,
        "maxabs_query": maxabs_index // DIM,
        "maxabs_dim": maxabs_index % DIM,
        "maxrel": maxrel,
        "relative_l2": relative_l2,
        "rmse": rmse,
        "violations": violations,
        "nonfinite": nonfinite,
        "pass": violations == 0 and nonfinite == 0,
        "gpu_sha256": sha256(gpu_path),
        "reference_sha256": sha256(ref_path),
        "output_path": rel(gpu_path),
        "reference_path": rel(ref_path),
        "first_violation_index": "",
        "first_violation_query": "",
        "first_violation_dim": "",
        "first_violation_gpu": "",
        "first_violation_reference": "",
        "first_violation_tolerance": "",
    }
    if violations:
        first = int(np.flatnonzero(violation_mask)[0])
        result.update({
            "first_violation_index": first,
            "first_violation_query": first // DIM,
            "first_violation_dim": first % DIM,
            "first_violation_gpu": float(gpu[first]),
            "first_violation_reference": float(ref[first]),
            "first_violation_tolerance": float(tolerance[first]),
        })
    return result


def key_values(line: str, prefix: str) -> dict[str, str]:
    assert line.startswith(prefix), line
    text = line[len(prefix):].strip()
    pairs = re.findall(r"(\w+)=([^\s]+)", text)
    return dict(pairs)


def main() -> None:
    assert (RUN / "SUITE_COMPLETE.txt").read_bytes() == b"OK"
    assert not (RUN / "SUITE_STOPPED.txt").exists()
    ref_gate = json.loads((ROOT / "references" / "summary.json").read_text(encoding="utf-8"))
    assert ref_gate["all_a_b_within_strict_tolerance"] is True
    ref_rows = read_csv(ROOT / "references" / "reference_comparison.csv")
    assert len(ref_rows) == 2 and all(row["pass"] == "True" for row in ref_rows)

    correctness_rows: list[dict[str, object]] = []
    jobs: dict[str, object] = {}
    capabilities: dict[str, object] = {}
    input_identity: dict[str, object] = {}

    for case, case_info in CASES.items():
        nk = int(case_info["nk_prime"])
        score_bytes = NQ * nk * 4
        input_identity[case] = {}
        reference_hashes = {}
        for variant in VARIANTS:
            name = f"{case}_{variant}"
            result_dir = RUN / name
            model_dir = MODELS / name
            assert result_dir.is_dir() and model_dir.is_dir(), name
            log = (result_dir / "fa-probe.txt").read_text(encoding="utf-8")
            stderr = (result_dir / "fa-probe.txt.stderr").read_text(encoding="utf-8")
            assert "FINE_EXIT=0" in log and "APP_FA_PROBE_EXIT=0" in log, name
            unexpected_stderr = [line for line in stderr.splitlines()
                                 if line.strip() and not line.startswith("[0 Maleoon 920]")]
            assert not unexpected_stderr, f"unexpected native stderr: {name}: {unexpected_stderr}"
            assert "NaN" not in log and "Inf" not in log, name
            lines = log.splitlines()
            runtime_line = next(line for line in lines if line.startswith("FINE_RUNTIME_SDPA "))
            runtime = key_values(runtime_line, "FINE_RUNTIME_SDPA")
            expected_path = "FP32_NONFUSED_QK_SOFTMAX_QKV" if variant == "baseline" else "C0_FP32_ONLINE_SOFTMAX_Bq4_Bkv32_Bd32"
            assert runtime["path"] == expected_path, (name, runtime)
            if variant == "baseline":
                assert runtime["flash"] == "0" and runtime["experimental_fp32"] == "0"
            else:
                assert runtime["flash"] == "1" and runtime["experimental_fp32"] == "1"
                assert runtime["coopmat"] == "0" and runtime["fa_local"] == "256,1,1"
                assert runtime["full_score_buffer_in_flash"] == "0"

            if not capabilities:
                for line in lines:
                    if line.startswith("FINE_DEVICE "):
                        capabilities["device"] = key_values(line, "FINE_DEVICE")
                        device_name = re.search(r"(?:^|\s)name=(.*?)\s+driver=", line)
                        assert device_name, line
                        capabilities["device"]["name"] = device_name.group(1)
                    elif line.startswith("FINE_TIMESTAMP "):
                        capabilities["timestamp"] = key_values(line, "FINE_TIMESTAMP")
                    elif line.startswith("FA_VULKAN_LIMITS "):
                        capabilities["vulkan_limits"] = key_values(line, "FA_VULKAN_LIMITS")
                    elif line.startswith("FA_SUBGROUP "):
                        capabilities["subgroup"] = key_values(line, "FA_SUBGROUP")
                    elif line.startswith("FA_FP32_OPTIONS "):
                        capabilities["fp32_options"] = key_values(line, "FA_FP32_OPTIONS")

            # Preserve original gpu_*.bin files and add descriptive aliases.
            raw_alias = result_dir / f"{variant}_sdpa_out.bin"
            final_alias = result_dir / f"{variant}_replay_out.bin"
            shutil.copyfile(result_dir / "gpu_3.bin", raw_alias)
            shutil.copyfile(result_dir / "gpu_out0.bin", final_alias)

            device_csv = read_csv(result_dir / "fine_correctness.csv")
            warm_rows = {row["label"]: row for row in device_csv if row["phase"] == "warmup"}
            cold_rows = {row["label"]: row for row in device_csv if row["phase"] == "cold"}
            assert set(warm_rows) == {"sdpa_3/ONNX_REFERENCE", "sdpa_3/PC_GOLDEN", "gemm_0/ONNX_REFERENCE"}
            for label, warm in warm_rows.items():
                cold = cold_rows[label]
                for field in ("maxabs", "maxrel", "relative_l2", "rms", "nonfinite", "violations", "pass"):
                    assert warm[field] == cold[field], f"unstable correctness metric: {name} {label} {field}"
                assert warm["pass"] == "1" and warm["violations"] == "0" and warm["nonfinite"] == "0"

            samples = read_csv(result_dir / "fine_samples.csv")
            sdpa_samples = [row for row in samples if row["layer_type"] == "SDPA"]
            assert len(sdpa_samples) == 2
            expected_dispatch = "6" if variant == "baseline" else "1"
            assert all(row["dispatch_count"] == expected_dispatch for row in sdpa_samples), name
            assert all(row["command_buffer_count"] == "1" and row["queue_submit_count"] == "1" for row in sdpa_samples)
            diagnostic_timing = [{
                "phase": row["phase"],
                "gpu_ms": float(row["gpu_ms"]),
                "host_encode_ms": float(row["host_encode_ms"]),
                "host_submit_wait_ms": float(row["host_submit_wait_ms"]),
                "dispatch_count": int(row["dispatch_count"]),
                "barrier_count": int(row["barrier_count"]),
                "command_buffer_count": int(row["command_buffer_count"]),
                "queue_submit_count": int(row["queue_submit_count"]),
                "fence_wait_count": int(row["fence_wait_count"]),
            } for row in sdpa_samples]

            alloc_sizes = [int(x) for x in re.findall(r"FA_ALLOC event=malloc[^\n]*requested_bytes=(\d+)", log)]
            if variant == "baseline":
                assert score_bytes in alloc_sizes, f"full Score allocation missing: {name}"
            else:
                assert score_bytes not in alloc_sizes, f"full Score allocated in Flash: {name}"
            peaks = [int(x) for x in re.findall(r"FINE_ITERATION_SUMMARY[^\n]*peak=(\d+)", log)]
            assert len(peaks) == 2 and len(set(peaks)) == 1

            comparisons = [
                ("sdpa_raw_vs_reference_a", raw_alias, model_dir / "reference_a_wb.bin", "sdpa_3/ONNX_REFERENCE"),
                ("sdpa_raw_vs_reference_b", raw_alias, model_dir / "reference_b_sdpa.bin", "sdpa_3/PC_GOLDEN"),
                ("final_replay", final_alias, model_dir / "ref_0.bin", "gemm_0/ONNX_REFERENCE"),
            ]
            job_pass = True
            for level, output, reference, label in comparisons:
                metrics = compare(output, reference)
                runner = warm_rows[label]
                assert math.isclose(float(metrics["maxabs"]), float(runner["maxabs"]), rel_tol=2e-10, abs_tol=1e-12)
                assert int(metrics["violations"]) == int(runner["violations"])
                assert int(metrics["nonfinite"]) == int(runner["nonfinite"])
                assert bool(metrics["pass"]) == (runner["pass"] == "1")
                job_pass &= bool(metrics["pass"])
                correctness_rows.append({"case": case, "variant": variant, "level": level, **metrics})
            assert job_pass, f"strict offline FAIL: {name}"

            # Reference files must be byte-identical to the frozen PC references.
            frozen_ref_dir = ROOT / "references" / case
            for filename in ("reference_a_wb.bin", "reference_b_sdpa.bin"):
                assert sha256(model_dir / filename) == sha256(frozen_ref_dir / filename)
            identity_files = ("input_0.bin", "input_1.bin", "input_2.bin", "ref_0.bin", "reference_a_wb.bin", "reference_b_sdpa.bin", "model.bin")
            hashes = {filename: sha256(model_dir / filename) for filename in identity_files}
            if variant == "baseline":
                reference_hashes = hashes
            else:
                assert hashes == reference_hashes, f"A/B inputs or weights differ: {case}"
            input_identity[case][variant] = hashes
            jobs[name] = {
                **case_info,
                "variant": variant,
                "strict_pass": job_pass,
                "runtime_path": runtime["path"],
                "score_elements_if_materialized": NQ * nk,
                "score_bytes_if_materialized": score_bytes,
                "score_mib_if_materialized": score_bytes / 2**20,
                "full_score_allocation_observed": score_bytes in alloc_sizes,
                "iteration_buffer_peak_bytes": peaks[0],
                "iteration_buffer_peak_mib": peaks[0] / 2**20,
                "diagnostic_only_timing": diagnostic_timing,
                "raw_output": rel(raw_alias),
                "final_output": rel(final_alias),
            }

    assert len(correctness_rows) == 12 and all(row["pass"] for row in correctness_rows)
    fieldnames = ["case", "variant", "level", *compare(next(iter(RUN.glob("*baseline/baseline_sdpa_out.bin"))), MODELS / "dynamic_topk_f007_l0_baseline" / "reference_a_wb.bin").keys()]
    with (ROOT / "offline_correctness.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(correctness_rows)
    # Standard-parser round trip validation.
    assert len(read_csv(ROOT / "offline_correctness.csv")) == 12

    # The executed runner printed 6316 bytes, but its formula counted only three
    # row-state floats rather than 3*Bq. Correct source-level declaration is 6352.
    bq, bkv, bd, pad, local_size = 4, 32, 32, 1, 256
    shared_floats = bq * (bd + pad) + bkv * (bd + pad) + bq * (bkv + pad) + local_size + 3 * bq
    shared_bytes = shared_floats * 4
    assert shared_bytes == 6352
    resources = {
        "Bq": bq, "Bkv": bkv, "Bd": bd, "local_size": local_size,
        "query_workgroup_count": NQ // bq,
        "source_declared_shared_bytes": shared_bytes,
        "source_declared_shared_kib": shared_bytes / 1024,
        "device_max_shared_bytes": int(capabilities["vulkan_limits"]["maxComputeSharedMemorySize"]),
        "workgroup_invocations_within_limit": local_size <= int(capabilities["vulkan_limits"]["maxComputeWorkGroupInvocations"]),
        "push_constant_bytes": 13 * 4,
        "device_max_push_constant_bytes": int(capabilities["vulkan_limits"]["maxPushConstantsSize"]),
        "storage_buffer_bindings": 5,
        "runner_reported_shared_bytes": 6316,
        "runner_report_correction": "Instrument formula used +3 instead of +3*Bq row-state floats; add 36 bytes. No device rerun or binary change performed.",
        "actual_register_count": None,
        "actual_spill_count": None,
        "register_spill_limitation": "Core Vulkan exposes no generic compiled-kernel register/spill query; values remain unknown.",
    }
    summary = {
        "scope": "Two FP32 Cross Replay correctness smokes only; no 24-case performance A/B and no speedup conclusion.",
        "suite_complete": True,
        "all_12_offline_comparisons_strict_pass": True,
        "all_violations": sum(int(row["violations"]) for row in correctness_rows),
        "all_nonfinite": sum(int(row["nonfinite"]) for row in correctness_rows),
        "reference_gate": ref_gate,
        "capabilities": capabilities,
        "resources": resources,
        "jobs": jobs,
        "identical_inputs_weights_and_references_within_each_case": True,
        "dynamic_smr_limitation": "Replay begins after token selection and excludes recent-frame score statistics, Top-K/MTP mask generation, FIFO updates, and video closed-loop execution.",
    }
    (ROOT / "smoke_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    evidence: set[Path] = set()
    for directory in (ROOT / "references", MODELS, RUN):
        evidence.update(path for path in directory.rglob("*") if path.is_file())
    explicit = [
        ROOT / "generate_references.py", ROOT / "prepare_device_models.py", ROOT / "validate_smoke.py",
        ROOT / "gpu_fa_graph.cpp", ROOT / "gpu_fa_bridge.cpp", ROOT / "fa_gpu_server.py",
        ROOT / "device_run.json", ROOT / "device_hilog_snapshot.txt", ROOT / "device_hilog_after_smoke.txt",
        ROOT / "offline_correctness.csv", ROOT / "smoke_summary.json", ROOT / "PHASE3_SMOKE_REPORT.md",
        ROOT / "ncnn_src/src/layer/sdpa.h", ROOT / "ncnn_src/src/layer/sdpa.cpp",
        ROOT / "ncnn_src/src/layer/vulkan/sdpa_vulkan.cpp",
        ROOT / "ncnn_src/src/layer/vulkan/shader/sdpa_fa_fp32.comp",
        ROOT / "ncnn_build/src/layer/vulkan/shader/sdpa_fa_fp32.comp.hex.h",
        ROOT / "ncnn_build/src/layer/vulkan/shader/sdpa_fa_fp32.text2hex.txt",
        ROOT / "ncnn_build/src/layer_shader_type_enum.h", ROOT / "ncnn_build/src/layer_shader_registry.h",
        ROOT / "ncnn_build/src/libncnn.a",
        WORKSPACE / "dependencies/sdpa_vulkan.cpp",
        WORKSPACE / "pc/structured_memory/gpu_fine_profile/ncnn_source_20261020/src/src/layer/vulkan/sdpa_vulkan.cpp",
        WORKSPACE / "pc/structured_memory/gpu_fine_profile/ncnn_source_20261020/src/src/layer/vulkan/shader/sdpa_fa.comp",
        WORKSPACE / "pc/structured_memory/gpu_fine_profile/ncnn_source_20261020/build-ohos-arm64/src/libncnn.a",
        WORKSPACE / "entry/src/main/cpp/CMakeLists.txt", WORKSPACE / "entry/src/main/module.json5",
        WORKSPACE / "entry/src/main/resources/base/profile/main_pages.json",
        WORKSPACE / "entry/src/main/ets/gpuprobe/GpuFaAbility.ets", WORKSPACE / "entry/src/main/ets/pages/GpuFa.ets",
        WORKSPACE / "entry/build/default/intermediates/cmake/default/obj/arm64-v8a/libgpu_fa_probe.so",
        WORKSPACE / "entry/build/default/intermediates/stripped_native_libs/default/arm64-v8a/libgpu_fa_probe.so",
        WORKSPACE / "entry/build/default/outputs/default/entry-default-signed.hap",
        WORKSPACE / "pc/structured_memory/flash_attention/P3_PHASE3_APPROVAL.txt",
    ]
    evidence.update(path for path in explicit if path.is_file())
    with (ROOT / "evidence_hashes.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "bytes", "sha256"])
        writer.writeheader()
        for path in sorted(evidence, key=lambda p: rel(p)):
            writer.writerow({"path": rel(path), "bytes": path.stat().st_size, "sha256": sha256(path)})
    hash_rows = read_csv(ROOT / "evidence_hashes.csv")
    assert len({row["path"] for row in hash_rows}) == len(hash_rows)
    print(json.dumps({
        "status": "PASS",
        "offline_comparisons": len(correctness_rows),
        "violations": summary["all_violations"],
        "nonfinite": summary["all_nonfinite"],
        "evidence_files_hashed_this_run": len(hash_rows),
        "shared_bytes_corrected": shared_bytes,
        "speedup_conclusion": None,
    }, indent=2))


if __name__ == "__main__":
    main()
