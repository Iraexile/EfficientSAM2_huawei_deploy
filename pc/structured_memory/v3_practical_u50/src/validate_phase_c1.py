"""Validate Phase C.1 evidence separately from the native correctness decision."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RAW = ROOT / "results/raw/phase_c/cpu"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_map(report: str):
    result = {}
    for line in report.splitlines():
        match = re.match(r"^(CHECK(?:_INT|_BANK)?) (F\d\d) (\S+).*violations=(\d+)", line)
        if match:
            result[(match.group(2), match.group(3))] = int(match.group(4)) == 0
            continue
        match = re.match(r"^CHECK_INT (F\d\d) (\S+) different=(\d+)", line)
        if match:
            result[(match.group(1), match.group(2))] = int(match.group(3)) == 0
            continue
        match = re.match(r"^CHECK_BANK (F\d\d) (\S+) different_bits=(\d+)", line)
        if match:
            result[(match.group(1), match.group(2))] = int(match.group(3)) == 0
    return result


def main():
    protocol = load(ROOT / "configs/phase_c1_protocol.json")
    reference = load(ROOT / "results/phase_c1/reference_consistency.json")
    memory_reference = load(ROOT / "results/phase_c1/video/e0_memory_encoder_fp32_reference.json")
    export_c0 = load(ROOT / "results/phase_c1/video/export_f07_c0.json")
    export_c2 = load(ROOT / "results/phase_c1/video/export_f07_c2.json")
    ulp = load(ROOT / "results/phase_c1/f0_ulp_intervention.json")
    phase_c = load(ROOT / "results/phase_c/analysis.json")
    old_phase_c = load(ROOT / "results/phase_c/strict_validation.json")
    regression = load(ROOT / "results/phase_c1/regression_checks.json")
    frozen_same_input = load(ROOT / "results/phase_c1/frozen_same_input_memory_encoder.json")
    c0_analysis = load(ROOT / "results/phase_c1/analysis_video_c1_c0_none.json")
    c2_analysis = load(ROOT / "results/phase_c1/analysis_video_c1_c2_none.json")
    c0_report = (RAW / "video_c1_c0_none/video_report.txt").read_text(encoding="utf-8")
    c2_report = (RAW / "video_c1_c2_none/video_report.txt").read_text(encoding="utf-8")
    old_report = (RAW / "video_dogagility_f00_f07/video_report.txt").read_text(encoding="utf-8")
    c0_final = re.findall(r"^PHASE_C_VIDEO_SMOKE_(PASS|FAIL) frames=8 violations=(\d+).*mode=C0 reference_injection=0$",
                          c0_report, re.MULTILINE)
    c2_final = re.findall(r"^PHASE_C_VIDEO_SMOKE_(PASS|FAIL) frames=8 violations=(\d+).*mode=C2 reference_injection=0$",
                          c2_report, re.MULTILINE)
    if not c0_final or not c2_final:
        raise RuntimeError("Missing complete no-injection C0/C2 final records")
    native_pass = c2_final[-1][0] == "PASS" and int(c2_final[-1][1]) == 0
    first_failure = next((line for line in c0_report.splitlines()
                          if (line.startswith("CHECK ") and not line.endswith("violations=0"))
                          or (line.startswith("CHECK_INT ") and " different=0 " not in line)
                          or (line.startswith("CHECK_BANK ") and " different_bits=0 " not in line)), None)
    old_checks, c0_checks = check_map(old_report), check_map(c0_report)
    common = [key for key in old_checks if key in c0_checks and 1 <= int(key[0][1:]) <= 6]
    common_outcomes_equal = all(old_checks[key] == c0_checks[key] for key in common)
    checks = {
        "protocol_base_commit": protocol["base_commit"] == "22eb7fa54adaf92f9362c268407f255615e5b3ad",
        "tolerances_unchanged": protocol["float_atol"] == protocol["float_rtol"] == 1e-4,
        "e0_reference_consistency": reference["status"] == "PASS",
        "memory_encoder_reference": memory_reference["status"] == "PASS" and memory_reference["all_ort_checks_pass"],
        "f07_exports": export_c0["status"] == export_c2["status"] == "PASS",
        "single_ulp_intervention": ulp["same_argmax_as_native"] and not ulp["final_acceptance_eligible"],
        "offline_regressions": regression["status"] == "PASS",
        "frozen_same_input_cross_backend_diagnostic": frozen_same_input["status"] == "PASS" and
                                                       not frozen_same_input["final_acceptance_eligible"] and
                                                       not frozen_same_input["causal_state_modified"],
        "c0_complete_no_injection": bool(c0_final),
        "c2_complete_no_injection": bool(c2_final) and c2_analysis["final_acceptance_eligible"],
        "c2_actual_native_smr_ids": len(c2_analysis["smr_records"]) == 4 and
                                    all(row["id_source"] == "native_returned_ids" for row in c2_analysis["smr_records"]),
        "f01_f06_common_e0_outcomes_reproduced": common_outcomes_equal,
        "phase_c_performance_preserved": phase_c["primary_c2_vs_c0_repeatable_positive"] and
                                         abs(phase_c["overall_latency_reduction_percent"] - 11.593670975325722) < 1e-12,
        "phase_c_strict_fail_preserved": old_phase_c["status"] == "FAIL",
        "historical_phase_a_fail_preserved": phase_c["historical_phase_a_fail_unchanged"],
    }
    result = {
        "status": "PASS" if native_pass else "FAIL",
        "evidence_validation": "PASS" if all(checks.values()) else "FAIL",
        "native_causal_video_correctness": native_pass,
        "final_c0": c0_final[-1], "final_c2": c2_final[-1],
        "first_c0_failure": first_failure,
        "f01_f06_common_check_count": len(common),
        "checks": checks,
        "native_numerical_repair_implemented": False,
        "infrastructure_crlf_repair_implemented": True,
        "repair_note": "Only the test-harness CRLF defect was fixed. No tolerance relaxation, reference write-back, midpoint clamp or algorithm change is permitted without a located numerical implementation defect.",
        "phase_c_performance_primary": "PASS",
        "phase_c_combined_reduction_percent": phase_c["overall_latency_reduction_percent"],
        "phase_c_strict_validation": "FAIL", "historical_phase_a": "FAIL",
    }
    out = ROOT / "results/phase_c1/strict_validation.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    evidence_files = [ROOT / "configs/phase_c1_protocol.json",
                      ROOT / "results/phase_c1/reference_consistency.json",
                      ROOT / "results/phase_c1/f0_ulp_intervention.json",
                      ROOT / "results/phase_c1/frozen_same_input_memory_encoder.json",
                      ROOT / "results/phase_c1/regression_checks.json",
                      ROOT / "results/phase_c1/infrastructure_incidents.json",
                      ROOT / "results/phase_c1/hap_manifest.json",
                      ROOT / "results/phase_c1/video/e0_memory_encoder_fp32_reference.json",
                      ROOT / "results/phase_c1/video/export_f07_c0.json",
                      ROOT / "results/phase_c1/video/export_f07_c2.json",
                      ROOT / "results/phase_c1/analysis_video_c1_c0_none.json",
                      ROOT / "results/phase_c1/analysis_video_c1_c2_none.json"]
    for suite in ("video_c1_c0_none", "video_c1_c0_frozen_memory_inputs", "video_c1_c2_none"):
        directory = RAW / suite
        evidence_files += [directory / name for name in ("probe.txt", "samples.csv", "video_report.txt")]
        evidence_files += sorted(directory.glob("diag_*.bin"))
    manifest = {"base_commit": protocol["base_commit"], "files": [
        {"path": str(path.relative_to(ROOT)).replace("\\", "/"), "bytes": path.stat().st_size, "sha256": sha256(path)}
        for path in evidence_files], "raw_device_tensors_committed": False}
    (ROOT / "results/phase_c1/evidence_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
