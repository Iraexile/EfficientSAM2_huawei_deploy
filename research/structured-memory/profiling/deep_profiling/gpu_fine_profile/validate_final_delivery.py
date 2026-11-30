"""Read-only consistency checks for the final report, tables, figures and manifest."""
from pathlib import Path
import hashlib
import json
import math
import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUN = ROOT / "pc" / "device_results" / "gpu_fine_profile" / "run1"
DYNAMIC_RUN = ROOT / "pc" / "device_results" / "gpu_fine_profile" / "dynamic_run1"
FIGURE_NAMES = [
    "fig1_host_vs_gpu_shares",
    "fig2_g0_operator_gpu_time",
    "fig3_dynamic_sdpa_vs_nk",
    "fig4_theory_vs_measured",
    "fig5_host_gpu_overlap",
]


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


report = (ROOT / "GPU_FINE_PROFILING_VALIDATION_REPORT.md").read_text(encoding="utf-8")
for required_text in [
    "80.86%、93.13%、93.07%",
    "99.12%～99.52%",
    "执行成功、数值精度未达原标准的诊断样本",
    "目前没有足够证据支持当前 Window Pack 实现的系统级收益",
    "Selection/QKV/RoPE/FFN=N/A",
    "设备端参考为原始 WB 最终输出",
]:
    assert required_text in report, required_text

expected_rows = {
    "table_a.csv": 5,
    "table_b.csv": 27,
    "table_c_full.csv": 1517,
    "table_c_representative.csv": 15,
    "table_d.csv": 27,
    "table_e.csv": 9,
    "table_f.csv": 9,
}
for name, expected in expected_rows.items():
    actual = len(pd.read_csv(HERE / "final_tables" / name))
    assert actual == expected, (name, actual, expected)

g0 = pd.read_csv(RUN / "case_metrics.csv").set_index("graph")
e0 = pd.read_csv(DYNAMIC_RUN / "case_metrics.csv")
expected_g0 = {
    "memattn_k01": (8524.653732, 6893.038528, 80.860041, "PASS"),
    "memattn_k07": (30201.958498, 28125.690976, 93.125388, "DIAGNOSTIC_PRECISION_FAIL"),
    "memattn_steady": (29813.655351, 27747.888992, 93.071073, "DIAGNOSTIC_PRECISION_FAIL"),
}
for graph, (total, sdpa, share, correctness) in expected_g0.items():
    row = g0.loc[graph]
    assert math.isclose(row.total_gpu_p50_ms, total, rel_tol=0, abs_tol=1e-5)
    assert math.isclose(row.sdpa_gpu_p50_ms, sdpa, rel_tol=0, abs_tol=1e-5)
    assert math.isclose(row.sdpa_percent_of_measured_path, share, rel_tol=0, abs_tol=1e-5)
    assert row.correctness.startswith(correctness)
assert len(e0) == 24 and set(e0.correctness) == {"PASS"}
assert round(e0.sdpa_percent_of_measured_path.min(), 2) == 99.12
assert round(e0.sdpa_percent_of_measured_path.max(), 2) == 99.52
validation = json.loads((DYNAMIC_RUN / "validation.json").read_text(encoding="utf-8"))
assert len(validation["graphs"]) == 24
assert all(v["measured_iterations"] == 10 and v["all_correct"] and not v["errors"]
           and v["max_violations"] == 0 and v["max_nonfinite"] == 0
           for v in validation["graphs"].values())
for frame in [g0.reset_index(), e0]:
    for column in ["theory_sdpa_gflops", "theory_gemm_gflops", "sdpa_gpu_p50_ms", "gemm_gpu_p50_ms"]:
        assert (frame[column] > 0).all(), column

for name in FIGURE_NAMES:
    qa = json.loads((HERE / "figures" / f"{name}.collision-audit.json").read_text(encoding="utf-8"))
    assert qa["verdict"] == "PASS" and qa["summary"]["fail"] == 0 and qa["summary"]["warn"] == 0
    with Image.open(HERE / "figures" / f"{name}.png") as image:
        dpi = image.info.get("dpi", (0, 0))
        assert all(299 <= value <= 301 for value in dpi), (name, dpi)

manifest = json.loads((HERE / "repro_manifest.json").read_text(encoding="utf-8"))
assert len(manifest["dynamic_cases"]) == 24
assert sum(len(v) for v in manifest["raw_results"].values()) == 184
assert len(manifest["final_assets"]) == 35
assert manifest["dynamic_reference_semantics"].startswith("Dynamic ref_0.bin is the original WB final output")
essential = {
    "model.param", "model.bin", "source.onnx", "status.json", "files.json",
    "inputs.txt", "refs.txt", "input_0.bin", "input_1.bin", "input_2.bin", "ref_0.bin",
}
for case, data in manifest["dynamic_cases"].items():
    assert essential <= set(data["files"]), case
    directory = HERE / "dynamic_models" / case
    status = json.loads((directory / "status.json").read_text(encoding="utf-8"))
    assert data["files"]["source.onnx"]["sha256"] == status["onnx_sha256"]
    assert data["files"]["model.param"]["sha256"] == status["ncnn_param_sha256"]
    assert data["files"]["model.bin"]["sha256"] == status["ncnn_bin_sha256"]
    for name in essential:
        assert sha256(directory / name) == data["files"][name]["sha256"], (case, name)

for relative, item in manifest["final_assets"].items():
    assert ".qa_deps" not in relative and "collision-audit.pdf" not in relative
    assert sha256(ROOT / relative) == item["sha256"], relative

print("FINAL DELIVERY VALIDATION: PASS")
print("Verified: report scope, A-F rows, G0/E0 metrics, 24x10 dynamic correctness, five 300-dpi figures, QA, dynamic hashes, final asset hashes")
