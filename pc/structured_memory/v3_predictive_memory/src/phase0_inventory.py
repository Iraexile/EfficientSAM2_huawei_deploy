"""Read-only Phase 0 asset, NPZ-schema, and environment inventory.

Large files are streamed for SHA-256. NPZ array headers are read directly from
ZIP members, so candidate tensors are never decompressed by this inventory.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
SM = ROOT / "pc" / "structured_memory"
OUT = HERE / "results" / "summary"
CORRECTNESS = HERE / "results" / "correctness"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def relative(path: Path) -> str:
    return path.resolve().relative_to(ROOT).as_posix()


def run_command(command: list[str]) -> str | None:
    try:
        result = subprocess.run(command, cwd=ROOT, check=True, capture_output=True, text=True)
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def npz_schema(path: Path) -> dict:
    arrays = {}
    with zipfile.ZipFile(path) as archive:
        for info in archive.infolist():
            if not info.filename.endswith(".npy"):
                continue
            with archive.open(info) as member:
                version = np.lib.format.read_magic(member)
                if version == (1, 0):
                    shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(member)
                elif version == (2, 0):
                    shape, fortran_order, dtype = np.lib.format.read_array_header_2_0(member)
                else:
                    raise ValueError(f"Unsupported NPY format {version} in {path}")
            arrays[Path(info.filename).stem] = {
                "shape": list(shape), "dtype": str(dtype),
                "fortran_order": bool(fortran_order),
                "uncompressed_bytes": int(info.file_size),
                "compressed_bytes": int(info.compress_size),
            }
    return {"path": relative(path), "array_count": len(arrays), "arrays": arrays}


def collect_assets() -> dict[str, Path]:
    assets: dict[str, Path] = {}

    def add(path: Path, category: str) -> None:
        if path.is_file():
            assets[relative(path)] = path
            categories[relative(path)] = category

    def add_tree(path: Path, category: str, suffixes: set[str] | None = None) -> None:
        if not path.exists():
            return
        for item in sorted(path.rglob("*")):
            if item.is_file() and (suffixes is None or item.suffix.lower() in suffixes):
                add(item, category)

    categories: dict[str, str] = {}
    for path in [
        ROOT / "pc/checkpoints/sam2.1_hiera_tiny.pt",
        ROOT / "pc/vendor/Efficient-SAM2/sam2/configs/sam2.1/sam2.1_hiera_t.yaml",
        ROOT / "pc/vendor/Efficient-SAM2/sam2/modeling/memory_attention.py",
        ROOT / "pc/vendor/Efficient-SAM2/sam2/modeling/sam/transformer.py",
        ROOT / "pc/vendor/Efficient-SAM2/sam2/modeling/sam2_base.py",
        ROOT / "pc/vendor/Efficient-SAM2/sam2/modeling/sam2_utils.py",
        ROOT / "pc/vendor/Efficient-SAM2/build_model/window_bypass.py",
        SM / "p0_smr_trace.py",
    ]:
        add(path, "model_vendor")
    add_tree(ROOT / "pc/golden/video18", "bedroom18_video", {".jpg"})
    for config in ("full", "topk", "mtp"):
        add_tree(SM / "p0" / config, "p0_raw", {".npz", ".npy", ".json", ".jsonl"})
    for config in ("topk", "mtp"):
        add_tree(SM / "p1/layer_io" / config, "p1_frozen_replay", {".npz"})
    add_tree(SM / "p1/closed", "p1_closed_loop", {".npz", ".json", ".csv"})
    for path in [
        ROOT / "pc/p4/historical_evidence_index.csv",
        ROOT / "pc/p4/P4_REPRODUCTION.md",
        ROOT / "pc/p4/P4_EXECUTIVE_SUMMARY.md",
        ROOT / "pc/p4/P4_SDPA_DISPATCH_PROFILING_REPORT.md",
    ]:
        add(path, "p4_profile")
    add_tree(ROOT / "pc/p4/results", "p4_profile", {".json", ".csv"})
    for case in sorted((SM / "gpu_fine_profile/dynamic_models").glob("dynamic_*")):
        for name in ("status.json", "files.json", "shapes.txt"):
            add(case / name, "frozen_dynamic_case")
    add_tree(SM / "v3_selector/results/raw", "mvp01_raw")
    add_tree(SM / "v3_selector/results/quality", "mvp01_quality")
    add_tree(SM / "v3_selector/src", "mvp01_source", {".py"})
    add_tree(SM / "v3_layer_sensitivity/results/attribution/raw", "mvp02_attribution_raw", {".npz"})
    add_tree(SM / "v3_layer_sensitivity/results/closed_loop", "mvp02_closed_loop", {".npz", ".json", ".csv"})
    add_tree(SM / "v3_layer_sensitivity/results/summary", "mvp02_provenance", {".json", ".csv"})
    add_tree(SM / "v3_layer_sensitivity/results/correctness", "mvp02_correctness", {".json", ".csv"})
    add_tree(SM / "v3_layer_sensitivity/src", "mvp02_source", {".py"})
    add(HERE / "EXPERIMENT_PROTOCOL.md", "mvp03_protocol")
    return {path: categories[path] for path in assets}, assets


def inventory_assets() -> dict:
    categories, assets = collect_assets()
    records = []
    for index, (name, path) in enumerate(sorted(assets.items()), 1):
        record = {
            "path": name, "category": categories[name],
            "size_bytes": path.stat().st_size, "sha256": sha256_file(path),
        }
        records.append(record)
        if index % 100 == 0:
            print(f"Hashed {index}/{len(assets)} assets", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "phase0_asset_inventory.jsonl").open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    category_summary = {}
    for record in records:
        item = category_summary.setdefault(record["category"], {"files": 0, "bytes": 0})
        item["files"] += 1
        item["bytes"] += record["size_bytes"]
    return {
        "asset_count": len(records),
        "total_bytes": sum(record["size_bytes"] for record in records),
        "categories": category_summary,
        "inventory_file": "results/summary/phase0_asset_inventory.jsonl",
        "hash_method": "SHA-256 over streamed file bytes; 8 MiB chunks",
    }


def inspect_schemas() -> dict:
    selected = [
        SM / "v3_layer_sensitivity/results/closed_loop/raw/D3_Protect_L0.npz",
        SM / "v3_layer_sensitivity/results/closed_loop/raw/D0_E0.npz",
        SM / "v3_selector/results/raw/importance/dynamic_topk_f007_l1.npz",
        SM / "p1/layer_io/topk/layerio_f007_l1.npz",
    ]
    selected += [
        SM / f"v3_layer_sensitivity/results/attribution/raw/dynamic_topk_f007_l{layer}.npz"
        for layer in range(4)
    ]
    schemas = [npz_schema(path) for path in selected if path.exists()]
    (OUT / "phase0_npz_schemas.json").write_text(
        json.dumps({"header_only": True, "files": schemas}, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    d3 = next(item for item in schemas if item["path"].endswith("D3_Protect_L0.npz"))
    d3_keys = set(d3["arrays"])
    return {
        "schema_file_count": len(schemas),
        "d3_array_count": len(d3_keys),
        "d3_has_q_post_rope": any("q_post_rope" in key for key in d3_keys),
        "d3_has_k_post_rope": any("k_post_rope" in key for key in d3_keys),
        "d3_has_v_post_rope": any("v_post_rope" in key for key in d3_keys),
        "d3_has_block_min_max": any("block_min" in key or "block_max" in key for key in d3_keys),
    }


def inspect_d3() -> dict:
    events_path = SM / "v3_layer_sensitivity/results/closed_loop/selection_events_D3_Protect_L0.json"
    events = json.loads(events_path.read_text(encoding="utf-8"))
    per_layer = {str(layer): sum(event["layer"] == layer for event in events) for layer in range(4)}
    block_counts = sorted({len(event.get("block_ids", [])) for event in events})
    summary_path = SM / "v3_layer_sensitivity/results/closed_loop/strict_d_closed_loop_summary.csv"
    with summary_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    d3 = next(row for row in rows if row["run_id"] == "D3_Protect_L0")
    return {
        "event_count": len(events), "per_layer_event_count": per_layer,
        "frames": sorted({event["frame"] for event in events}),
        "distinct_recorded_block_counts": block_counts,
        "budgets": [256, 128, 128, 128],
        "mean_iou": float(d3["selector_interval_mean_iou"]),
        "median_iou": float(d3["selector_interval_median_iou"]),
        "min_iou": float(d3["selector_interval_min_iou"]),
        "quality_gate_pass": d3["quality_gate_pass"].lower() == "true",
        "quality_reference": "E0 agreement, not ground-truth accuracy",
    }


def environment() -> dict:
    try:
        import torch
        torch_info = {
            "torch": torch.__version__, "cuda": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "gpu_capability": list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None,
            "torch_num_threads": torch.get_num_threads(),
            "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
            "tf32_cudnn": torch.backends.cudnn.allow_tf32,
        }
    except ImportError:
        torch_info = {"torch": None, "cuda_available": False}
    return {
        "python": sys.version, "python_executable": sys.executable,
        "platform": platform.platform(), "machine": platform.machine(),
        "processor": platform.processor(), "cpu_count_logical": os.cpu_count(),
        **torch_info,
        "nvidia_smi_identity": run_command([
            "nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"
        ]),
        "nvidia_smi_point_sample_not_profiling": run_command([
            "nvidia-smi", "--query-gpu=temperature.gpu,clocks.sm,clocks.mem,power.draw", "--format=csv,noheader"
        ]),
        "windows_nvidia_driver_version": run_command([
            "powershell.exe", "-NoProfile", "-Command",
            '(Get-CimInstance Win32_VideoController | Where-Object { $_.Name -like "*NVIDIA*" } | Select-Object -First 1).DriverVersion',
        ]),
        "git_head": run_command(["git", "rev-parse", "HEAD"]),
        "git_branch": run_command(["git", "branch", "--show-current"]),
        "git_worktree_has_changes": bool(run_command(["git", "status", "--porcelain"])),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    CORRECTNESS.mkdir(parents=True, exist_ok=True)
    env = environment()
    (OUT / "phase0_environment.json").write_text(json.dumps(env, indent=2, ensure_ascii=False), encoding="utf-8")
    inventory = inventory_assets()
    schemas = inspect_schemas()
    d3 = inspect_d3()
    video_dirs = sorted(path.name for path in (ROOT / "pc/golden").iterdir() if path.is_dir())
    required = {
        "checkpoint": (ROOT / "pc/checkpoints/sam2.1_hiera_tiny.pt").is_file(),
        "vendor_actual_wb_source": (ROOT / "pc/vendor/Efficient-SAM2/build_model/window_bypass.py").is_file(),
        "bedroom18_18_frames": len(list((ROOT / "pc/golden/video18").glob("*.jpg"))) == 18,
        "d3_events": (SM / "v3_layer_sensitivity/results/closed_loop/selection_events_D3_Protect_L0.json").is_file(),
        "d3_raw": (SM / "v3_layer_sensitivity/results/closed_loop/raw/D3_Protect_L0.npz").is_file(),
        "24_dynamic_case_statuses": len(list((SM / "gpu_fine_profile/dynamic_models").glob("dynamic_*/status.json"))) == 24,
        "mvp01_e0_quality": (SM / "v3_selector/results/quality/topk_E0_B100/video_res_masks.npz").is_file(),
    }
    gaps = {
        "independent_calibration_video_found_in_pc_golden": any(name != "video18" for name in video_dirs),
        "video_directories": video_dirs,
        "d3_candidate_qkv_requires_recapture": not all([
            schemas["d3_has_q_post_rope"], schemas["d3_has_k_post_rope"], schemas["d3_has_v_post_rope"]
        ]),
        "d3_block_metadata_requires_recapture": not schemas["d3_has_block_min_max"],
        "fixed_id_replay_equivalence_verified": False,
        "fixed_id_replay_status": "NOT RUN in Phase 0; required before Phase A timing",
        "metadata_cross_frame_validity_verified": False,
        "actual_adjacent_frame_low_rank_query_availability": "NOT RUN; requires causal capture",
        "pc_profiling_tools": "PyTorch CUDA Event and torch.profiler available; no reusable D3 PC timing result found",
    }
    result = {
        "phase": "0", "inventory": inventory, "schemas": schemas, "d3": d3,
        "required_assets": required, "gaps": gaps,
        "scope": "Read-only inventory; no historical experiment rerun and no Phase A-E execution",
    }
    (OUT / "phase0_inventory_summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    execution_pass = all(required.values()) and len(d3["frames"]) == 11 and d3["event_count"] == 44
    validation = {
        "phase": "0", "status": "PASS" if execution_pass else "FAIL",
        "required_assets": required,
        "d3_quality_gate_pass_preserved": d3["quality_gate_pass"],
        "phase0_pass_is_not_research_hypothesis_pass": True,
        "qkv_and_metadata_gaps_are_explicit": gaps["d3_candidate_qkv_requires_recapture"] and gaps["d3_block_metadata_requires_recapture"],
        "fixed_id_replay_equivalence_verified": False,
    }
    (CORRECTNESS / "phase0_validation.json").write_text(json.dumps(validation, indent=2), encoding="utf-8")
    # Path.write_text uses the platform newline by default. Keep generated
    # evidence LF-only so Windows reruns pass the repository whitespace gate.
    for directory in (OUT, CORRECTNESS):
        for path in directory.glob("phase0_*"):
            if path.is_file():
                data = path.read_bytes()
                if b"\r\n" in data:
                    path.write_bytes(data.replace(b"\r\n", b"\n"))
    print(json.dumps(validation, indent=2), flush=True)
    if not execution_pass:
        raise SystemExit("Phase 0 required-asset validation failed")


if __name__ == "__main__":
    main()
