"""Record hashes and non-secret provenance for the isolated fine-profiling delivery.

This script only reads experiment assets and writes repro_manifest.json. It does not
run device experiments, rebuild models, or include signing credentials/QA packages.
"""
from pathlib import Path
import hashlib
import json

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUN = ROOT / "pc" / "device_results" / "gpu_fine_profile" / "run1"
DYNAMIC_RUN = ROOT / "pc" / "device_results" / "gpu_fine_profile" / "dynamic_run1"
DYNAMIC_MODELS = HERE / "dynamic_models"
GRAPHS = ["memattn_k01", "memattn_k07", "memattn_steady"]
FIGURES = [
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


def record(path):
    return {
        "path": str(path.resolve()),
        "size": path.stat().st_size,
        "sha256": sha256(path),
    }


def relative(path):
    return path.resolve().relative_to(ROOT.resolve()).as_posix()


manifest = {
    "experiment": "Mate 80 ncnn Vulkan fine profiling",
    "source_release": "ncnn 20261020 full-source; timestamp and independent counters enabled only in diagnostic copy",
    "precision": {
        "fp16_packed": False,
        "fp16_storage": False,
        "fp16_arithmetic": False,
        "fp16_uniform": False,
    },
    "iterations": {"cold": 1, "warmup": 3, "measured": 10},
    "timing_scope": "Per-layer query0 before forward and query1 after forward/unpack; includes internal GPU barriers; excludes CPU submit/wait and readback",
    "dynamic_replay_scope": "Cross SDPA + Cross Output Projection + required Permute/Reshape only; Selection, QKV Projection, RoPE and FFN were not replayed on device",
    "dynamic_reference_semantics": "Dynamic ref_0.bin is the original WB final output stored in the source P1 NPZ. Generic ONNX_REFERENCE log labels must not be interpreted literally for dynamic replay.",
    "diagnostic_precision_samples": ["memattn_k07", "memattn_steady"],
    "exclusions": [
        "local .qa_deps packages",
        "collision-audit overlay PDFs",
        "signing configuration, passwords and private keys",
        "unrelated historical baseline files",
    ],
    "files": {},
    "graphs": {},
    "dynamic_cases": {},
    "raw_results": {},
    "tool_audit": {},
    "final_assets": {},
    "missing_optional_files": [],
}


def add_file(path, section="files", required=True):
    if not path.exists():
        if required:
            raise FileNotFoundError(path)
        manifest["missing_optional_files"].append(relative(path) if path.is_absolute() else str(path))
        return
    manifest[section][relative(path)] = record(path)


# Diagnostic native source, app integration, ncnn source/shader and build provenance.
code_and_build_files = [
    HERE / "native" / "gpu_fine_graph.cpp",
    ROOT / "entry" / "src" / "main" / "cpp" / "CMakeLists.txt",
    ROOT / "entry" / "src" / "main" / "cpp" / "gpu_fine_bridge.cpp",
    ROOT / "entry" / "src" / "main" / "ets" / "pages" / "GpuFine.ets",
    HERE / "ncnn_source_20261020" / "ncnn-20261020-full-source.zip",
    HERE / "ncnn_source_20261020" / "src" / "src" / "command.cpp",
    HERE / "ncnn_source_20261020" / "src" / "src" / "command.h",
    HERE / "ncnn_source_20261020" / "src" / "src" / "layer" / "vulkan" / "sdpa_vulkan.cpp",
    HERE / "ncnn_source_20261020" / "src" / "src" / "layer" / "vulkan" / "shader" / "sdpa_cross.comp",
    HERE / "ncnn_source_20261020" / "build-ohos-arm64" / "src" / "libncnn.a",
    HERE / "fine_gpu_server.py",
    HERE / "summarize_fine.py",
    HERE / "analyze_fine_stages.py",
    HERE / "prepare_dynamic_replay.py",
    HERE / "audit_historical.py",
    HERE / "theory_flops.py",
    HERE / "query_sparsity_theory.py",
    HERE / "generate_final_report.py",
    HERE / "generate_final_figures.py",
    HERE / "prepare_repro.py",
    HERE / "validate_final_delivery.py",
    HERE / "device_run.json",
    HERE / "device_dynamic_run.json",
    HERE / "device_dynamic_smoke.json",
]
for path in code_and_build_files:
    add_file(path, required=False)

# Original fixed-shape G0 graph assets; no source model is modified.
for graph in GRAPHS:
    directory = ROOT / "experiments" / "artifacts" / "gpu-suite" / graph
    manifest["graphs"][graph] = {
        p.name: record(p)
        for p in sorted(directory.iterdir())
        if p.is_file() and p.suffix in {".param", ".bin", ".txt"}
    }

# Every dynamic case: converted models, original/intermediate ONNX, device inputs,
# references, source trace arrays, shape lists, conversion logs and status metadata.
preparation_path = DYNAMIC_MODELS / "preparation.json"
add_file(preparation_path)
preparation = json.loads(preparation_path.read_text(encoding="utf-8"))
if len(preparation) != 24:
    raise ValueError(f"Expected 24 dynamic cases, found {len(preparation)}")
for item in sorted(preparation, key=lambda x: x["case"]):
    case = item["case"]
    directory = DYNAMIC_MODELS / case
    status = json.loads((directory / "status.json").read_text(encoding="utf-8"))
    files = {
        p.name: record(p)
        for p in sorted(directory.iterdir())
        if p.is_file()
    }
    manifest["dynamic_cases"][case] = {
        "config": status["config"],
        "frame": status["frame"],
        "layer": status["layer"],
        "Nk": status["N_k"],
        "Nk_pruned": status["N_k_p"],
        "device_scope": status["device_scope"],
        "reference": status["reference"],
        "source_npz": status["source_npz"],
        "source_npz_sha256": status["source_npz_sha256"],
        "status": status["status"],
        "files": files,
    }

# Raw per-iteration CSVs, aggregates, correctness and suite completion records.
for name, directory in [("G0_run1", RUN), ("E0_dynamic_run1", DYNAMIC_RUN)]:
    manifest["raw_results"][name] = {
        relative(p): record(p)
        for p in sorted(directory.rglob("*"))
        if p.is_file() and p.suffix.lower() in {".csv", ".json", ".txt"}
    }

# Independent audits, theory calculations and tool investigation logs.
for pattern in ["audit_*.csv", "audit_*.json", "theory_*.csv", "theory_*.json", "theory_*.log", "query_sparsity_theory.csv"]:
    for path in sorted(HERE.glob(pattern)):
        add_file(path)
for path in sorted((HERE / "tool_audit").rglob("*")):
    if path.is_file():
        add_file(path, section="tool_audit")

# Final report tables, five figure sets and their machine-readable QA results.
for path in sorted((HERE / "final_tables").glob("*.csv")):
    add_file(path, section="final_assets")
for name in FIGURES:
    for suffix in [".png", ".pdf", ".svg", ".alignment.json", ".collision-audit.json"]:
        add_file(HERE / "figures" / f"{name}{suffix}", section="final_assets")
for path in [
    ROOT / "GPU_FINE_PROFILING_VALIDATION_REPORT.md",
    ROOT / "HISTORICAL_RESULTS_ERRATA.md",
    ROOT / "QUERY_SPARSITY_FEASIBILITY.md",
]:
    add_file(path, section="final_assets")

hap = ROOT / "entry" / "build" / "default" / "outputs" / "default" / "entry-default-signed.hap"
if hap.exists():
    # Hash only the signed artifact; never record its signing configuration.
    manifest["signed_hap"] = record(hap)

output = HERE / "repro_manifest.json"
output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
print(
    "Recorded",
    len(manifest["files"]),
    "code/analysis files,",
    len(manifest["graphs"]),
    "G0 graphs,",
    len(manifest["dynamic_cases"]),
    "dynamic cases,",
    sum(len(v) for v in manifest["raw_results"].values()),
    "raw result files, and",
    len(manifest["final_assets"]),
    "final assets",
)
