"""Strict evidence validation for V3-MVP05 Phase C (stdlib only)."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = ROOT / "results/phase_c"
RAW = ROOT / "results/raw/phase_c/cpu"
CASES = ["bike_f07_o0", "blackswan_f25_o0", "dogsjump_f33_o2", "cows_f52_o0"]
MODES = ["c0", "c1", "c2"]
REPORTS = [
    "MVP05_PHASE_C_ONLINE_ARCHITECTURE.md",
    "MVP05_PHASE_C_CORRECTNESS_REPORT.md",
    "MVP05_PHASE_C_ONLINE_PERFORMANCE_REPORT.md",
    "MVP05_PHASE_C_RESEARCH_DECISION.md",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def numerical_check_pass(check: dict) -> bool:
    """Honor the two explicit schemas emitted by np_metrics without weakening either."""
    if "pass" in check:
        return (check.get("pass") is True and check.get("violations", 0) == 0
                and check.get("nonfinite", 0) == 0)
    return check.get("exact_equal") is True and check.get("different_elements") == 0


def probe_check(directory: Path) -> tuple[bool, dict]:
    path = directory / "probe.txt"
    if not path.is_file() or (directory / "app_error.txt").exists():
        return False, {"suite": directory.name, "reason": "missing probe or app_error present"}
    text = path.read_text(encoding="utf-8", errors="replace")
    compares = [line for line in text.splitlines() if line.startswith("COMPARE ")]
    integers = [line for line in text.splitlines() if line.startswith("COMPARE_INT ")]
    valid = ("MVP05_B1_EXIT=0" in text and "backend=CPU fp16=false" in text and "threads=4" in text
             and bool(compares) and all("violations=0" in line and "nonfinite=0" in line for line in compares)
             and all("exact=1" in line for line in integers))
    return valid, {"suite": directory.name, "float_comparisons": len(compares), "integer_comparisons": len(integers)}


def main() -> None:
    checks = []

    def record(name: str, passed: bool, detail):
        checks.append({"name": name, "pass": bool(passed), "detail": detail})

    protocol = load(ROOT / "configs/phase_c_protocol.json")
    record("frozen_protocol", protocol["base_commit"] == "0dae1f9e59146cc0d69189a4b235762081fbc1d1"
           and protocol["execution"]["threads"] == 4 and not protocol["execution"]["fp16"]
           and protocol["decision"]["sample_filtering_after_observation"] is False,
           {"protocol_id": protocol["protocol_id"], "base_commit": protocol["base_commit"]})

    export_files = sorted(RESULTS.glob("export_*.json"))
    export_details = []
    export_ok = len(export_files) == 5
    for path in export_files:
        data = load(path)
        records = data.get("records", [])
        ok = (data.get("status") == "PASS" and len(records) == 3
              and data.get("current_layer_output_feeds_next_layer") is True
              and data.get("all_4096_formal_queries") is True
              and data.get("all_outputs_pass_strict_tolerance") is True)
        for item in records:
            ok = (ok and item.get("status") == "PASS" and item.get("serial_layers") == 4
                  and item.get("block_id_inputs") == [] and item.get("injected_downstream_features") is False
                  and all(numerical_check_pass(check) for check in item.get("ort_checks", []))
                  and all(numerical_check_pass(check) for check in item.get("runtime_reference_checks", [])))
        ok = ok and all(numerical_check_pass(check) for check in data.get("p0_p1_direct_checks", []))
        export_ok = export_ok and ok
        export_details.append({"case": data.get("case_id"), "pass": ok, "records": len(records),
                               "p0_p1_direct_checks": len(data.get("p0_p1_direct_checks", []))})
    record("runtime_graph_onnx_exports", export_ok, export_details)

    ms_details = []
    ms_ok = True
    for case in CASES:
        for mode in MODES:
            path = ROOT / f"artifacts/phase_c_models/{case}/{mode}/manifest.json"
            data = load(path)
            ok = (data.get("status") == "PASS" and data.get("serial_layers") == 4
                  and data.get("block_id_inputs") == [] and data.get("injected_downstream_features") is False
                  and all(numerical_check_pass(check) for check in data.get("ort_checks", []))
                  and all(numerical_check_pass(check) for check in data.get("runtime_reference_checks", [])))
            ms_ok = ms_ok and ok
            ms_details.append({"case": case, "mode": mode, "pass": ok, "onnx_sha256": data.get("onnx_sha256")})
    record("formal_ms_models", ms_ok and len(ms_details) == 12, ms_details)

    raw_details = []
    raw_ok = True
    for case in CASES:
        for kind in ("smoke", "abba"):
            suite = RAW / f"{kind}_{case}"
            ok, detail = probe_check(suite)
            if kind == "abba" and (suite / "samples.csv").is_file():
                with (suite / "samples.csv").open(encoding="utf-8", newline="") as handle:
                    rows = list(csv.DictReader(handle))
                formal = [row for row in rows if row["phase"] == "formal"]
                counts = {mode: sum(row["model"] == mode for row in formal) for mode in MODES}
                ok = ok and len(rows) == 216 and len(formal) == 180 and counts == {mode: 60 for mode in MODES}
                detail.update({"all_samples": len(rows), "formal_samples": len(formal), "formal_by_mode": counts})
            raw_ok = raw_ok and ok
            raw_details.append({"pass": ok, **detail})
    record("device_smoke_and_abba", raw_ok and len(raw_details) == 8, raw_details)

    memory_details = []
    memory_ok = True
    pid_pattern = re.compile(r"PID stage=\S+ pid=(\d+)")
    for case in CASES:
        for mode in MODES:
            suite = RAW / f"memory_{case}_{mode}"
            ok, detail = probe_check(suite)
            text = (suite / "probe.txt").read_text(encoding="utf-8", errors="replace") if (suite / "probe.txt").is_file() else ""
            pids = sorted(set(pid_pattern.findall(text)))
            hwm = [int(value) for value in re.findall(r"PROCESS stage=\S+ vmrss_kb=\S+ vmhwm_kb=(\d+)", text)]
            ok = ok and len(pids) == 1 and bool(hwm) and max(hwm) > 0
            memory_ok = memory_ok and ok
            memory_details.append({"pass": ok, **detail, "pid_count": len(pids), "pids": pids,
                                   "vmhwm_kb": max(hwm) if hwm else None})
    record("fresh_process_memory", memory_ok and len(memory_details) == 12, memory_details)

    analysis_path = RESULTS / "analysis.json"
    analysis = load(analysis_path) if analysis_path.is_file() else {}
    device_samples_path = RESULTS / "device_samples.csv"
    device_sample_count = 0
    if device_samples_path.is_file():
        with device_samples_path.open(encoding="utf-8", newline="") as handle:
            device_sample_count = sum(1 for _ in csv.DictReader(handle))
    analysis_ok = (analysis.get("status") == "PASS" and analysis.get("formal_sample_count") == 720
                   and analysis.get("all_sample_count") == 864 and device_sample_count == 864
                   and analysis.get("all_raw_samples_retained") is True
                   and analysis.get("sample_filtering") is False
                   and analysis.get("fresh_process_memory_complete") is True
                   and analysis.get("historical_phase_a_fail_unchanged") is True)
    record("statistical_analysis", analysis_ok, {
        "all_sample_count": analysis.get("all_sample_count"), "device_sample_count": device_sample_count,
        "formal_sample_count": analysis.get("formal_sample_count"),
        "primary_c2_vs_c0_repeatable_positive": analysis.get("primary_c2_vs_c0_repeatable_positive"),
        "secondary_10_percent_by_case": analysis.get("secondary_10_percent_by_case"),
    })

    reference = load(ROOT / "artifacts/phase_c_video/reference/manifest.json")
    video_export = load(RESULTS / "video/video_export_manifest.json")
    prompt = load(ROOT / "artifacts/phase_c_video_models/F00_mask_prompt/manifest.json")
    hap = load(RESULTS / "video/hap_manifest.json")
    recovery = load(RESULTS / "video/input_recovery.json")
    memory_reference = load(RESULTS / "video/memory_encoder_fp32_reference.json")
    queue_meta = load(ROOT / "artifacts/phase_c_queue/video_dogagility_f00_f07/suite.json")
    expected_cache_tag = sha256(ROOT / "artifacts/phase_c_video_bundle/manifest.json")
    video_suite = RAW / "video_dogagility_f00_f07"
    video_probe = (video_suite / "probe.txt").read_text(encoding="utf-8", errors="replace") if (video_suite / "probe.txt").is_file() else ""
    video_report = (video_suite / "video_report.txt").read_text(encoding="utf-8", errors="replace") if (video_suite / "video_report.txt").is_file() else ""
    video_rows = []
    if (video_suite / "samples.csv").is_file():
        with (video_suite / "samples.csv").open(encoding="utf-8", newline="") as handle:
            video_rows = list(csv.DictReader(handle))
    video_final = next((line for line in reversed(video_report.splitlines()) if line.startswith("PHASE_C_VIDEO_SMOKE_")), "")
    video_execution_ok = (reference.get("status") == "PASS" and reference.get("condition_memory_unmodified") is True
                and reference.get("online_selection_frames") == [7] and reference.get("event_count") == 4
                and video_export.get("status") == "PASS" and len(video_export.get("records", [])) == 7
                and prompt.get("status") == "PASS" and prompt.get("dropout_nodes_remaining") == 0
                and prompt.get("inference_dropout_nodes_removed") == 7
                and all(check.get("pass") for check in prompt.get("ort_checks", []))
                and prompt.get("pointer_vs_causal_memory", {}).get("pass") is True
                and hap.get("status") == "PASS"
                and recovery.get("status") == "PASS" and recovery.get("all_seven_shifted_checks_exact") is True
                and memory_reference.get("status") == "PASS" and memory_reference.get("full_video_rerun") is False
                and memory_reference.get("all_causal_bf16_storage_exact") is True
                and len(memory_reference.get("records", [])) == 8
                and all(item.get("causal_bf16_storage_exact") and item.get("ort_check", {}).get("pass")
                        for item in memory_reference.get("records", []))
                and queue_meta.get("cache_tag") == expected_cache_tag
                and hap.get("native_library_present") is True
                and ("MVP05_PHASE_C_VIDEO_EXIT=0" in video_probe or "MVP05_PHASE_C_VIDEO_EXIT=1" in video_probe)
                and video_final.startswith(("PHASE_C_VIDEO_SMOKE_PASS", "PHASE_C_VIDEO_SMOKE_FAIL"))
                and "frames=8" in video_final and len(video_rows) == 8
                and not (video_suite / "app_error.txt").exists())
    video_correctness_ok = (video_execution_ok and "MVP05_PHASE_C_VIDEO_EXIT=0" in video_probe
                            and video_final.startswith("PHASE_C_VIDEO_SMOKE_PASS")
                            and "frames=8 violations=0" in video_final)
    video_detail = {
        "sequence": reference.get("sequence"), "frames": reference.get("frames"),
        "short_clip_not_complete_sequence": reference.get("short_clip_not_complete_sequence"),
        "frame_rows": len(video_rows), "hap_sha256": hap.get("sha256"),
        "input_recovery_status": recovery.get("status"),
        "shifted_mapping_checks": len(recovery.get("shifted_mapping_checks", [])),
        "all_seven_shifted_checks_exact": recovery.get("all_seven_shifted_checks_exact"),
        "memory_fp32_reference_status": memory_reference.get("status"),
        "memory_fp32_reference_records": len(memory_reference.get("records", [])),
        "cache_tag": queue_meta.get("cache_tag"), "cache_tag_matches_bundle": queue_meta.get("cache_tag") == expected_cache_tag,
        "final_line": video_final,
    }
    record("native_causal_video_execution", video_execution_ok, video_detail)
    record("native_causal_video_correctness", video_correctness_ok, video_detail)

    report_details = {name: (ROOT / name).is_file() and (ROOT / name).stat().st_size > 1000 for name in REPORTS}
    reproduction = (ROOT / "REPRODUCTION.md").read_text(encoding="utf-8")
    reports_ok = all(report_details.values()) and "Phase C" in reproduction
    record("reports_and_reproduction", reports_ok, report_details)

    evidence_files = sorted(path for path in RAW.rglob("*") if path.is_file())
    evidence = {
        "status": "PASS", "hash": "SHA-256", "file_count": len(evidence_files),
        "files": [{"path": str(path.relative_to(ROOT)).replace("\\", "/"), "bytes": path.stat().st_size,
                   "sha256": sha256(path)} for path in evidence_files],
    }
    (RESULTS / "evidence_manifest.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    result = {
        "status": "PASS" if all(item["pass"] for item in checks) else "FAIL",
        "meaning": "Execution and evidence validation only; the separately reported performance decision may be positive or negative.",
        "checks": checks,
        "primary_c2_vs_c0_repeatable_positive": analysis.get("primary_c2_vs_c0_repeatable_positive"),
        "historical_phase_a_fail_unchanged": True,
        "evidence_file_count": len(evidence_files),
    }
    (RESULTS / "strict_validation.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
