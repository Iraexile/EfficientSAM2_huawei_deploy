from __future__ import annotations

import csv
import hashlib
import json
import re
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUN = "qk-cf01-preflight-20261130-130047"
RESULTS = ROOT / "device_results" / RUN
CASES = ["dynamic_topk_f007_l0_qk", "dynamic_mtp_f007_l1_qk"]
TOLERANCE = "abs(gpu-ref) <= 1e-4 + 1e-4*abs(ref); violations=0; nonfinite=0"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def parse_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames is not None, f"missing CSV header: {path}"
        rows = list(reader)
        for line_number, row in enumerate(rows, 2):
            assert None not in row, f"extra CSV fields: {path}:{line_number}"
            assert all(v is not None for v in row.values()), f"missing CSV fields: {path}:{line_number}"
        return rows


def canonical_composite(path: Path) -> str:
    payload = json.loads(path.read_text(encoding="utf-8"))
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def vulkan_api(value: int) -> str:
    variant = (value >> 29) & 0x7F
    major = (value >> 22) & 0x7F
    minor = (value >> 12) & 0x3FF
    patch = value & 0xFFF
    prefix = f"variant {variant}, " if variant else ""
    return f"{prefix}{major}.{minor}.{patch}"


precheck = json.loads((ROOT / "hash_precheck" / "input_reference_hashes.json").read_text(encoding="utf-8"))
build = json.loads((ROOT / "artifacts" / "build_manifest.json").read_text(encoding="utf-8"))
probe_raw = json.loads((ROOT / "device_probe" / "device_probe_raw.json").read_text(encoding="utf-8"))
probe = {item["name"]: item for item in probe_raw}

# Standard CSV validation is mandatory even for a failed preflight.
csv_files = [ROOT / "QK_CF01_HASH_AUDIT.csv"]
csv_files += [RESULTS / case / "qk_input_checks.csv" for case in CASES]
csv_validation = {}
for path in csv_files:
    rows = parse_csv(path)
    csv_validation[str(path.relative_to(ROOT)).replace("\\", "/")] = {"rows": len(rows), "parse_pass": True}

# Freeze hashes of the actual device-returned shader artifacts in the audit CSV.
audit_path = ROOT / "QK_CF01_HASH_AUDIT.csv"
audit_rows = parse_csv(audit_path)
fieldnames = ["scope", "case", "member", "bytes", "sha256", "status", "definition"]
existing_keys = {(r["scope"], r["case"], r["member"], r["definition"]) for r in audit_rows}
for case in CASES:
    for scope, filename, definition in [
        ("shader", "qk_current_loaded.spv", "SHA-256 of device-returned post-local-size-injection SPIR-V bytes used for Pipeline creation; not a direct read of Vulkan private ShaderModule internals"),
        ("shader_pre_local", "qk_current_pre_local.spv", "SHA-256 of device-returned ncnn compile_spirv_module output before fixed local-size injection"),
        ("shader_source_device", "qk_current_shader_source.comp", "SHA-256 of actual linked embedded registry source bytes returned by the device"),
    ]:
        path = RESULTS / case / filename
        digest = sha256(path)
        key = (scope, case, str(path), definition)
        if key not in existing_keys:
            audit_rows.append({
                "scope": scope,
                "case": case,
                "member": str(path),
                "bytes": str(path.stat().st_size),
                "sha256": digest,
                "status": "COMPUTED_THIS_RUN",
                "definition": definition,
            })
            existing_keys.add(key)
with audit_path.open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(audit_rows)
parse_csv(audit_path)
csv_validation["QK_CF01_HASH_AUDIT.csv"]["rows"] = len(audit_rows)

cases = {}
loaded_hashes = {}
source_hashes = {}
pre_local_hashes = {}
for case in CASES:
    case_dir = RESULTS / case
    expected = precheck["cases"][case]
    log = (case_dir / "fine-probe.txt").read_text(encoding="utf-8")
    device_match = re.search(r"^QK_CF01_DEVICE name=(.*?) api=(\d+) driver=(\d+) vendor=(\d+) device=(\d+) compute_queue_family=(\d+)$", log, re.M)
    timestamp_match = re.search(r"^QK_CF01_TIMESTAMP valid_bits=(\d+) period_ns=([0-9.eE+-]+)$", log, re.M)
    config_match = re.search(r"^QK_CF01_CONFIG M=(\d+) N=(\d+) K=(\d+) transB=(\d+) scale=([0-9.eE+-]+) scale_bits=(\d+) output_elements=(\d+) execution_count=(\d+) warmup=(\d+) measured=(\d+)$", log, re.M)
    assert device_match and timestamp_match and config_match, f"missing device/config markers: {case}"
    shape = expected["shape"]
    assert [int(config_match.group(i)) for i in (1, 2, 3, 4)] == [shape["M"], shape["N"], shape["K"], shape["transB"]]
    assert int(config_match.group(7)) == shape["M"] * shape["N"]
    assert int(config_match.group(9)) == 0 and int(config_match.group(10)) == 0
    input_rows = parse_csv(case_dir / "qk_input_checks.csv")
    assert [r["tag"] for r in input_rows] == ["input_A", "input_B"]
    expected_input_elements = [shape["M"] * shape["K"], shape["N"] * shape["K"]]
    for row, elements in zip(input_rows, expected_input_elements):
        assert int(row["elements"]) == elements
        assert row["violations"] == "0" and row["nonfinite"] == "0" and row["pass"] == "1"
        assert float(row["maxabs"]) == 0.0 and float(row["maxrel"]) == 0.0
    source_path = case_dir / "qk_current_shader_source.comp"
    pre_local_path = case_dir / "qk_current_pre_local.spv"
    loaded_path = case_dir / "qk_current_loaded.spv"
    source_hashes[case] = sha256(source_path)
    pre_local_hashes[case] = sha256(pre_local_path)
    loaded_hashes[case] = sha256(loaded_path)
    assert source_hashes[case] == precheck["identity_precheck"]["shader_source_sha256"]
    for path in (pre_local_path, loaded_path):
        assert path.stat().st_size % 4 == 0
        assert struct.unpack("<I", path.read_bytes()[:4])[0] == 0x07230203
    output_parts = sorted(case_dir.glob("gpu_output_*.bin"))
    exit_match = re.search(r"^APP_QK_CF01_PREFLIGHT_EXIT=(\d+)$", log, re.M)
    failure_match = re.search(r"^QK_CF01_FAILURE (.*)$", log, re.M)
    correctness_path = case_dir / "qk_correctness.csv"
    timestamp_path = case_dir / "qk_timestamp_capability.csv"
    smoke_status_path = case_dir / "qk_smoke_status.txt"
    timestamp_ok_count = log.count("QK_CF01_TIMESTAMP_OK")
    smoke_pass_marker = "QK_CF01_SMOKE_PASS" in log
    exit_code = int(exit_match.group(1)) if exit_match else None
    correctness_completed = correctness_path.exists() and smoke_status_path.exists() and bool(output_parts)
    numerical_comparison_performed = False
    if correctness_completed:
        # This branch is retained for a complete artifact set; the current failed run does not enter it.
        import numpy as np
        got = np.concatenate([np.fromfile(p, dtype="<f4") for p in output_parts])
        ref_parts = []
        for member in expected["reference_members"]:
            source = Path(precheck["cases"][case].get("source_dir", ROOT / "hash_precheck" / case)) / member["name"]
            if not source.exists():
                source = ROOT / "hash_precheck" / case / member["name"]
            ref_parts.append(np.fromfile(source, dtype="<f4"))
        ref = np.concatenate(ref_parts)
        assert got.size == ref.size == shape["M"] * shape["N"]
        finite = np.isfinite(got) & np.isfinite(ref)
        error = np.abs(got.astype(np.float64) - ref.astype(np.float64))
        maxabs = float(np.max(error[finite])) if finite.any() else None
        maxrel = float(np.max(error[finite] / np.maximum(1e-12, np.abs(ref[finite].astype(np.float64))))) if finite.any() else None
        violations = int(np.count_nonzero(finite & (error > 1e-4 + 1e-4 * np.abs(ref.astype(np.float64)))))
        nonfinite = int(np.count_nonzero(~finite))
        numerical_comparison_performed = True
    else:
        maxabs = maxrel = None
        violations = nonfinite = None
    case_pass = bool(exit_code == 0 and smoke_pass_marker and timestamp_ok_count == 1 and correctness_completed and violations == 0 and nonfinite == 0)
    cases[case] = {
        "shape": shape,
        "expected_output_elements": shape["M"] * shape["N"],
        "expected_output_bytes": shape["M"] * shape["N"] * 4,
        "input_sha256": expected["input_sha256"],
        "reference_sha256": expected["reference_sha256"],
        "shader_source_sha256": source_hashes[case],
        "shader_pre_local_sha256": pre_local_hashes[case],
        "shader_sha256": loaded_hashes[case],
        "shader_spirv_magic_pass": True,
        "input_readback": {
            "pass": True,
            "rows": input_rows,
            "mapping": "A row-major MxK; B row-major NxK; float32",
        },
        "expected_output_mapping": "float32 row-major MxN; linear_index=m*N+n; chunks concatenated in numeric order",
        "output_parts": [p.name for p in output_parts],
        "output_shape_and_mapping_verified": False,
        "correctness_csv_present": correctness_path.exists(),
        "smoke_status_present": smoke_status_path.exists(),
        "timestamp_csv_present": timestamp_path.exists(),
        "timestamp_ok_marker_count": timestamp_ok_count,
        "actual_dispatch_confirmed": False,
        "exit_code": exit_code,
        "failure": failure_match.group(1) if failure_match else None,
        "failure_region": "after successful input A/B readback and before QK timestamp/output markers; exact failing Vulkan/native call not identified",
        "pc_independent_full_output_comparison_performed": numerical_comparison_performed,
        "maxabs": maxabs,
        "maxrel": maxrel,
        "violations": violations,
        "nonfinite": nonfinite,
        "tolerance": TOLERANCE,
        "formal_measured_samples": 0,
        "status": "PASS" if case_pass else "FAIL",
    }

assert len(set(loaded_hashes.values())) == 1, "QK loaded shader differs between cases"
assert len(set(source_hashes.values())) == 1, "QK source differs between cases"
assert len(set(pre_local_hashes.values())) == 1, "QK pre-local SPIR-V differs between cases"
shader_sha256 = next(iter(loaded_hashes.values()))
shader_source_sha256 = next(iter(source_hashes.values()))

first_log = (RESULTS / CASES[0] / "fine-probe.txt").read_text(encoding="utf-8")
device_match = re.search(r"^QK_CF01_DEVICE name=(.*?) api=(\d+) driver=(\d+) vendor=(\d+) device=(\d+) compute_queue_family=(\d+)$", first_log, re.M)
timestamp_match = re.search(r"^QK_CF01_TIMESTAMP valid_bits=(\d+) period_ns=([0-9.eE+-]+)$", first_log, re.M)
api_raw = int(device_match.group(2))
driver_raw = int(device_match.group(3))
capabilities = {
    "run": RUN,
    "device_serial": probe["targets"]["stdout"].strip(),
    "device_name": probe["product_name"]["stdout"].strip(),
    "model": probe["product_model"]["stdout"].strip(),
    "soc": {
        "value": "Kirin 9020",
        "status": "HISTORICAL_HANDOFF_ONLY_NOT_CONFIRMED_BY_THIS_RUN",
        "note": "const.product.hardware was unavailable; do not treat this as a fresh interface measurement",
    },
    "operating_system": {
        "fullname": probe["ohos_fullname"]["stdout"].strip(),
        "kernel": probe["uname"]["stdout"].strip(),
        "android_version": None,
        "note": "HarmonyOS device; Android version is not applicable and was not inferred",
    },
    "gpu": {
        "name": device_match.group(1),
        "api_version_raw": api_raw,
        "api_version_decoded": vulkan_api(api_raw),
        "driver_version_raw": driver_raw,
        "driver_version_hex": hex(driver_raw),
        "driver_version_decoded": None,
        "driver_decode_note": "Vendor-specific raw value retained; no unsupported standard-version decoding assumed",
        "vendor_id": int(device_match.group(4)),
        "device_id": int(device_match.group(5)),
        "compute_queue_family": int(device_match.group(6)),
    },
    "timestamp": {
        "valid_bits": int(timestamp_match.group(1)),
        "period_ns": float(timestamp_match.group(2)),
        "property_check_pass": int(timestamp_match.group(1)) > 0 and float(timestamp_match.group(2)) > 0,
        "actual_query_availability": "NOT_VERIFIED",
        "actual_query_availability_note": "Both cases exited before QK_CF01_TIMESTAMP_OK and qk_timestamp_capability.csv; nonzero properties alone do not prove a successful query round trip",
        "diagnostic_gpu_samples": 0,
        "formal_performance_samples": 0,
    },
    "thermal_interface": {
        "readable": False,
        "evidence": probe["thermal_list"]["stdout"].strip(),
    },
    "gpu_frequency_interface": {
        "readable": False,
        "evidence": probe["devfreq_list"]["stdout"].strip(),
        "frequency_fixed_assumption": False,
    },
    "wave1_prerequisite_pass": False,
}
write_json(ROOT / "QK_CF01_DEVICE_CAPABILITIES.json", capabilities)

hashes = {
    "QK_CURRENT": {
        "shader_sha256": shader_sha256,
        "shader_file": "device_results/<run>/<case>/qk_current_loaded.spv",
        "shader_hash_note": "Device-returned post-local-size-injection SPIR-V; identical in both cases; not repository GLSL or ncnn FNV source hash",
        "shader_source_sha256": shader_source_sha256,
        "shader_source_file": "device_results/<run>/<case>/qk_current_shader_source.comp",
        "build_sha256": build["build_sha256"],
        "build_file": "artifacts/qk-cf01-preflight-signed.hap",
        "build_composite_sha256": build["build_composite_sha256"],
        "build_composite_file": "artifacts/build_composite_manifest.json",
        "runner_sha256": "1b4bd5526ec841f0cf32a1ed0f8f1bb9ebcd38e7d54c109f8d5d92c8b2343303",
        "runner_file": "artifacts/libqk_cf01_preflight_probe.from_hap.so",
        "ncnn_version": build["ncnn_version"],
    },
    "cases": {case: {key: cases[case][key] for key in ("input_sha256", "reference_sha256", "shader_sha256", "shader_source_sha256", "shader_pre_local_sha256")} for case in CASES},
    "composite_definition": precheck["composite_definition"],
    "input_reference_composite_recheck": {},
}
for case in CASES:
    hashes["input_reference_composite_recheck"][case] = {}
    for kind, expected_key in [("input", "input_sha256"), ("reference", "reference_sha256")]:
        manifest = ROOT / "hash_precheck" / case / f"{kind}_manifest.json"
        actual = canonical_composite(manifest)
        expected = precheck["cases"][case][expected_key]
        assert actual == expected, f"composite mismatch: {case} {kind}: {actual} != {expected}"
        hashes["input_reference_composite_recheck"][case][kind] = {"sha256": actual, "match": True}

manifest = {
    "experiment": "QK-CF-01 Preflight & Hash Audit",
    "run": RUN,
    "overall_status": "FAIL",
    "scope": {
        "correctness_smoke_only": True,
        "warmup_samples": 0,
        "formal_measured_samples": 0,
        "wave1_started": False,
        "wave2_started": False,
        "slm1_or_gemm_executed": False,
        "new_kernel_developed": False,
        "remote_push": False,
    },
    "implementation": precheck["identity_precheck"],
    "device_capabilities_file": "QK_CF01_DEVICE_CAPABILITIES.json",
    "build": {
        "signed_hap": "artifacts/qk-cf01-preflight-signed.hap",
        "runner_from_hap": "artifacts/libqk_cf01_preflight_probe.from_hap.so",
        "build_manifest": "artifacts/build_manifest.json",
        "build_config": build["build_config"],
        "ncnn_version": build["ncnn_version"],
        "install_log": "install.log",
        "build_log": "build.log",
    },
    "hashes": hashes,
    "cases": cases,
    "stop_conditions_triggered": [
        "Top-K F7 L0 returned APP_QK_CF01_PREFLIGHT_EXIT=21 with unknown_exception before correctness output",
        "MTP F7 L1 returned APP_QK_CF01_PREFLIGHT_EXIT=21 with unknown_exception before correctness output",
        "Actual Vulkan Timestamp Query round trip was not verified",
    ],
    "wave1_all_prerequisites_satisfied": False,
    "action_taken": "Application force-stopped; file service stopped; no retry and no performance sampling",
}
write_json(ROOT / "QK_CF01_PREFLIGHT_MANIFEST.json", manifest)

validation = {
    "experiment": "QK-CF-01",
    "run": RUN,
    "overall_status": "FAIL",
    "standard_csv_parser_validation": csv_validation,
    "hash_audit_csv_parse_pass": True,
    "input_reference_composite_hash_recheck_pass": True,
    "device_shader_spirv_magic_and_size_pass": True,
    "same_shader_across_cases": True,
    "cases": {case: {
        "status": data["status"],
        "input_readback_pass": True,
        "output_present": bool(data["output_parts"]),
        "pc_independent_full_output_comparison_performed": data["pc_independent_full_output_comparison_performed"],
        "violations": data["violations"],
        "nonfinite": data["nonfinite"],
        "timestamp_actual_query_verified": False,
        "exit_code": data["exit_code"],
        "failure": data["failure"],
    } for case, data in cases.items()},
    "scope_guard": {
        "formal_measured_samples": 0,
        "wave1_started": False,
        "wave2_started": False,
        "note": "execution_count=1 is the intended smoke attempt; no QK dispatch was confirmed because both attempts failed before instrumentation/timestamp results",
    },
    "wave1_prerequisites_satisfied": False,
}
write_json(ROOT / "validation_summary.json", validation)

correctness_md = f"""# QK-CF-01 Correctness Smoke Report

## 结论

**FAIL。** 两个真实工作负载均未生成 QK 输出，因此不能计算或宣称 `violations=0`、`nonfinite=0`，也不能宣称 Shape、元素顺序或输出映射通过。输入 A/B 的设备读回对拍是独立前置检查，已通过；它不等于 QK 正确性通过。

严格判定口径为 `{TOLERANCE}`，未放宽容差。

| Case | 输入读回 | QK 输出 | maxabs | maxrel | violations | nonfinite | 退出码 | 结果 |
|---|---|---|---|---|---|---|---|---|
| Top-K F7 L0 | A/B PASS，maxabs=maxrel=0 | 未生成 | N/A | N/A | N/A | N/A | 21 | FAIL |
| MTP F7 L1 | A/B PASS，maxabs=maxrel=0 | 未生成 | N/A | N/A | N/A | N/A | 21 | FAIL |

`N/A` 表示没有输出可供比较，不表示数值为零或通过。

## 工作负载与预期映射

| Case | M | N | K | Scale | 预期元素数 | 预期输出字节 |
|---|---:|---:|---:|---:|---:|---:|
| Top-K F7 L0 | 4096 | 9240 | 256 | 0.0625 | 37,847,040 | 151,388,160 |
| MTP F7 L1 | 4096 | 14,767 | 256 | 0.0625 | 60,485,632 | 241,942,528 |

Reference 为 CUDA FP32、TF32=false。预期输出为 float32 row-major M×N，`linear_index=m*N+n`，Reference 分块按数字顺序拼接。两 Case 的 Reference 文件总字节与预期一致，复合哈希复核匹配。

## 输入与失败边界

- Top-K 输入元素数：A=1,048,576，B=2,365,440；输入读回 `violations=0`、`nonfinite=0`。
- MTP 输入元素数：A=1,048,576，B=3,780,352；输入读回 `violations=0`、`nonfinite=0`。
- 两 Case 均记录 `QK_CF01_FAILURE unknown_exception` 和 `APP_QK_CF01_PREFLIGHT_EXIT=21`。
- 失败发生在输入读回完成之后、任何 `QK_CF01_TIMESTAMP_OK`、输出 Shape 或输出文件出现之前。
- Runner 的非标准异常兜底只记录 `unknown_exception`，现有证据不能进一步定位到 output allocation、query pool、submit/wait、timestamp readback 或 output readback 中的某一步，也不能据此断言 QK Shader 本身已执行或失败。
- 因无 `gpu_output_*.bin`，PC 端无法开展独立全元素数值复算；该缺口明确保留，未用设备输入检查代替输出检查。

## Timestamp 与样本边界

两 Case 的队列属性均为 `timestampValidBits=64`、`timestampPeriod=156.25 ns`，但没有 Timestamp Query 成功结果。实际可用性记为 **NOT_VERIFIED**，不记为 PASS。没有诊断 GPU Kernel 时间，也没有任何正式性能样本。

`execution_count=1` 仅表示计划的一次 Smoke 尝试；没有证据确认一次 QK Dispatch 已完成。Warmup=0、Measured=0，Wave 1／Wave 2 均未启动。

## 原始证据

- `device_results/{RUN}/dynamic_topk_f007_l0_qk/fine-probe.txt`
- `device_results/{RUN}/dynamic_topk_f007_l0_qk/qk_input_checks.csv`
- `device_results/{RUN}/dynamic_mtp_f007_l1_qk/fine-probe.txt`
- `device_results/{RUN}/dynamic_mtp_f007_l1_qk/qk_input_checks.csv`
- `validation_summary.json`
"""
(ROOT / "QK_CF01_CORRECTNESS_SMOKE_REPORT.md").write_text(correctness_md, encoding="utf-8")

report_md = f"""# QK-CF-01 Preflight & Hash Audit Report

## 1. Preflight 判定

**FAIL。不满足进入 Wave 1 的前置条件。**

Top-K F7 L0 与 MTP F7 L1 都在输入读回通过后返回 `unknown_exception`（退出码 21），未产生 QK 输出、正确性 CSV 或实际 Timestamp Query 结果。已强制停止应用和文件服务；没有重试，没有正式 Measured，没有启动 Wave 1／Wave 2。

本报告不将输入读回通过误写为 QK 正确性通过，也不将缺失输出的 violations／nonfinite 写成零。

## 2. QK_CURRENT 确切身份

- ncnn `LayerShaderType::sdpa_cross`，Shader Type Index 301，ncnn `1.0.20261127`。
- FP32，`transB=1`，`scale=0.0625`，local size 8×8×1。
- `use_shader_local_memory=false`、`use_packing_layout=false`，全部 FP16 选项关闭，`use_cooperative_matrix=false`。
- 计划 Dispatch 为 `((N+3)/4, (M+3)/4, 1)`，每个 Case 一个 QK Dispatch；本轮失败前未确认实际 QK Dispatch 完成。
- Original 与 SLM0 都指向同一条 `sdpa_cross + use_shader_local_memory=false` 路径，不是两个实现，已去重为 **QK_CURRENT**。证据固定在 `hash_precheck/input_reference_hashes.json` 与构建源码快照。

## 3. 设备与 GPU 能力

| 项目 | 本轮结果 |
|---|---|
| 设备 | HUAWEI Mate 80，VYG-AL00，序列号 6XE0225B05030865 |
| 系统 | OpenHarmony-7.0.0.111，HongMeng Kernel 1.13.0 |
| SoC | Kirin 9020 仅为历史交接信息，本轮接口未新鲜确认 |
| GPU | Maleoon 920 |
| Vulkan API | raw={api_raw}，解码为 {vulkan_api(api_raw)} |
| GPU Driver | raw={driver_raw}（{hex(driver_raw)}）；厂商值未强行按标准版本解码 |
| Timestamp 属性 | validBits=64，period=156.25 ns |
| Timestamp 实际查询 | **NOT_VERIFIED**：没有成功结果或 Tick Delta |
| 温控接口 | 普通 shell 不可读：Permission denied |
| GPU 频率接口 | 普通 shell 不可读：Permission denied；未假定频率固定 |

完整原始值和限制见 `QK_CF01_DEVICE_CAPABILITIES.json`、`device_probe/device_probe_raw.json`。

## 4. 哈希冻结

### QK_CURRENT

| 类型 | SHA-256 | 对应文件／口径 |
|---|---|---|
| shader_sha256 | `{shader_sha256}` | 两 Case 相同的 `qk_current_loaded.spv` |
| shader_source_sha256 | `{shader_source_sha256}` | 设备回传的实际内嵌 `qk_current_shader_source.comp` |
| build_sha256 | `{build['build_sha256']}` | 实际安装的签名 HAP |
| build composite | `{build['build_composite_sha256']}` | 规范化构建组合清单 JSON |
| Runner | `1b4bd5526ec841f0cf32a1ed0f8f1bb9ebcd38e7d54c109f8d5d92c8b2343303` | 从签名 HAP 提取的 `.so`，与 stripped 输出一致 |

Shader 字节由设备端 ncnn `compile_spirv_module` 生成，再采用与 Pipeline 创建相同的固定 local-size 注入逻辑保存。`shader_sha256` 对应该设备回传的 post-injection SPIR-V；这不是直接读取 Vulkan 私有 ShaderModule 内部字节，也不是源码哈希或 ncnn FNV 哈希。

### 输入与 Reference

| Case | input_sha256 | reference_sha256 |
|---|---|---|
| Top-K F7 L0 | `{cases[CASES[0]]['input_sha256']}` | `{cases[CASES[0]]['reference_sha256']}` |
| MTP F7 L1 | `{cases[CASES[1]]['input_sha256']}` | `{cases[CASES[1]]['reference_sha256']}` |

Input／Reference 哈希是规范化 UTF-8 JSON 的 SHA-256，内容包括 kind、case，以及按顺序排列的成员 name、bytes、sha256；不是直接把多个二进制文件拼接后求哈希。两类的规范化复合哈希已独立复核匹配。逐文件成员、构建库和 Shader 哈希见 `QK_CF01_HASH_AUDIT.csv`。

## 5. 两个 Case 的正确性结果

两 Case 的输入 A/B 读回均为 `maxabs=0`、`maxrel=0`、`violations=0`、`nonfinite=0`。但是：

- 均返回 `unknown_exception`，退出码 21。
- 均无 `gpu_output_*.bin`、`qk_correctness.csv`、`qk_smoke_status.txt`。
- 输出 maxabs、maxrel、violations、nonfinite 均为 **N/A**，无法执行 PC 独立全元素复算。
- 输出 Shape、元素数量、顺序和 `m*N+n` 映射均 **未验证**。
- 结果均为 **FAIL**，详见 `QK_CF01_CORRECTNESS_SMOKE_REPORT.md`。

## 6. 尚未解决的问题

1. `unknown_exception` 的具体抛出位置与异常类型未知。只能界定在输入读回成功后、QK Timestamp／Output 标记前，不能擅自归因于 Shader、驱动或数值。
2. Timestamp 属性非零，但实际 Query 往返未验证。
3. 普通 shell 无温控和 GPU 频率读取权限，未来性能实验的温控与频率记录路径仍缺失。
4. SoC 名称沿用历史交接，不是本轮系统接口确认。

## 7. Wave 1 前置条件

| 前置项 | 状态 |
|---|---|
| QK_CURRENT 唯一身份 | PASS |
| 输入／Reference／Build／Shader Source／SPIR-V 哈希 | PASS |
| 设备与 Vulkan 属性记录 | PASS（含权限限制） |
| 实际 Timestamp Query 可用性 | FAIL／NOT_VERIFIED |
| Top-K F7 L0 独立正确性 Smoke | FAIL |
| MTP F7 L1 独立正确性 Smoke | FAIL |
| **全部前置条件** | **FAIL** |

正式样本数为 0；未引入 SLM1／GEMM，未开发或替换 Kernel，未修改模型、权重或历史基线，未推送远程。当前已暂停，必须重新审核失败处置后才能讨论 Wave 1。
"""
(ROOT / "QK_CF01_PREFLIGHT_REPORT.md").write_text(report_md, encoding="utf-8")

# Hash every delivery/evidence file except the hash list itself (self-hash is undefined).
evidence_path = ROOT / "evidence_hashes.csv"
files = sorted(p for p in ROOT.rglob("*") if p.is_file() and p != evidence_path and "__pycache__" not in p.parts)
with evidence_path.open("w", encoding="utf-8", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["path", "bytes", "sha256"])
    for path in files:
        writer.writerow([str(path.relative_to(ROOT)).replace("\\", "/"), path.stat().st_size, sha256(path)])
parse_csv(evidence_path)

print(json.dumps({
    "overall_status": "FAIL",
    "shader_sha256": shader_sha256,
    "shader_source_sha256": shader_source_sha256,
    "evidence_rows": len(files),
    "cases": {case: {"exit_code": data["exit_code"], "failure": data["failure"], "input_pass": True, "output_present": False} for case, data in cases.items()},
    "wave1_prerequisites_satisfied": False,
}, ensure_ascii=False, indent=2))
