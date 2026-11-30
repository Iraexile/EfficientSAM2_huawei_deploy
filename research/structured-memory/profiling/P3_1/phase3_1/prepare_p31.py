"""P3.1: freeze control-variable evidence and generate the fixed ABBA suite."""
from pathlib import Path
import csv, difflib, hashlib, json, subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
P3 = HERE.parent / "phase3"
P0 = ROOT / "pc/structured_memory/p0_smr_trace.py"
PREP = ROOT / "pc/structured_memory/gpu_fine_profile/dynamic_models/preparation.json"
CASES = ["dynamic_topk_f007_l0", "dynamic_mtp_f007_l1"]
ROUNDS = 3


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)
    with path.open(newline="", encoding="utf-8") as f:
        parsed = list(csv.reader(f))
    assert all(len(r) == len(fields) for r in parsed), path


def main():
    HERE.mkdir(exist_ok=True)
    preparation = json.loads(PREP.read_text(encoding="utf-8"))
    assert len(preparation) == 24
    selected = {x["case"]: x for x in preparation if x["case"] in CASES}
    assert set(selected) == set(CASES)
    assert selected[CASES[0]]["N_k_p"] == 9240
    assert selected[CASES[1]]["N_k_p"] == 14767
    assert all(x["dtype"] == "float32" and x["Nq"] == 4096 and x["head_dim"] == 256 for x in selected.values())

    param_rows, asset_rows = [], []
    for case in CASES:
        b = P3 / "device_models" / f"{case}_baseline"
        f = P3 / "device_models" / f"{case}_flash"
        bl = (b / "model.param").read_text(encoding="utf-8").splitlines()
        fl = (f / "model.param").read_text(encoding="utf-8").splitlines()
        changes = [(i + 1, x, y) for i, (x, y) in enumerate(zip(bl, fl)) if x != y]
        assert len(bl) == len(fl) and len(changes) == 1
        line, before, after = changes[0]
        assert before.endswith("19=0") and after.endswith("19=1")
        assert before[:-4] == after[:-4]
        diff = "\n".join(difflib.unified_diff(bl, fl, fromfile=str(b / "model.param"), tofile=str(f / "model.param"), lineterm="")) + "\n"
        (HERE / f"{case}_param.diff").write_text(diff, encoding="utf-8")
        param_rows.append({"case": case, "baseline_lines": len(bl), "flash_lines": len(fl), "changed_line_count": 1,
                           "changed_line": line, "only_change": "SDPA 19=0 -> 19=1", "pass": True,
                           "baseline_sha256": sha(b / "model.param"), "flash_sha256": sha(f / "model.param")})
        for name in ["model.bin", "input_0.bin", "input_1.bin", "input_2.bin", "ref_0.bin", "reference_a_wb.bin", "reference_b_sdpa.bin", "refs.txt", "inputs.txt", "shapes.txt"]:
            assert (b / name).read_bytes() == (f / name).read_bytes(), (case, name)
            asset_rows.append({"case": case, "file": name, "size": (b / name).stat().st_size,
                               "baseline_sha256": sha(b / name), "flash_sha256": sha(f / name), "byte_identical": True})

    original = ROOT / "pc/structured_memory/gpu_fine_profile/ncnn_source_20261020/src/src/layer/vulkan/sdpa_vulkan.cpp"
    isolated = P3 / "ncnn_src/src/layer/vulkan/sdpa_vulkan.cpp"
    a = original.read_text(encoding="utf-8").splitlines()
    b = isolated.read_text(encoding="utf-8").splitlines()
    source_diff = "\n".join(difflib.unified_diff(a, b, fromfile=str(original), tofile=str(isolated), lineterm="")) + "\n"
    (HERE / "sdpa_vulkan_baseline_isolation.diff").write_text(source_diff, encoding="utf-8")
    # All non-forward changes are opt-in experimental dispatch/selection; forward has only the explicit guard.
    assert '|| experimental_fp32_flash' in source_diff
    assert 'experimental_fp32_flash ? LayerShaderType::sdpa_fa_fp32' in source_diff
    assert 'if (experimental_fp32_flash && !(elemsize == 4' in source_diff
    marker = "    VkMat qk_cross(dst_seqlen, src_seqlen, num_heads, elemsize, opt.workspace_vkallocator);"
    baseline_region = b[b.index(marker):]
    original_region = a[a.index(marker):]
    assert baseline_region == original_region, "Non-fused tail changed"

    checkpoint = ROOT / "pc/checkpoints/sam2.1_hiera_tiny.pt"
    p0text = P0.read_text(encoding="utf-8")
    assert "build_sam2_video_predictor(CONFIG_YAML, CKPT" in p0text
    assert "build_WB_model(args, predictor" in p0text
    assert "predictor.disable_WB = True" in p0text
    metas = {cfg: json.loads((ROOT / f"pc/structured_memory/p0/{cfg}/run_meta.json").read_text(encoding="utf-8")) for cfg in ["topk", "mtp"]}
    for meta in metas.values():
        assert meta["ckpt_sha256"] == sha(checkpoint)
        assert meta["policy"]["disable_WB"] is True and meta["num_frames_run"] == 18
    provenance = {
        "status": "PASS", "replay_count": len(preparation), "frames_per_mask_source": [7, 12, 17], "layers": [0, 1, 2, 3],
        "mask_sources": ["topk", "mtp"], "model": "SAM2.1 Hiera Tiny via Efficient-SAM2 build_sam2_video_predictor",
        "config_yaml": "configs/sam2.1/sam2.1_hiera_t.yaml", "checkpoint": str(checkpoint), "checkpoint_sha256": sha(checkpoint),
        "trace_script": str(P0), "replay_preparation_script": str(ROOT / "pc/structured_memory/gpu_fine_profile/prepare_dynamic_replay.py"),
        "predictor_class_factory": "sam2.sam2_video_predictor.SAM2VideoPredictor; build_sam2_video_predictor default vos_optimized=False selects this target",
        "smr_attachment": "build_WB_model(args, predictor, selected_layers=[])",
        "disable_WB": True, "disable_WB_meaning": "encoder Window Bypass disabled; original dynamic SMR memory-attention pruning remains active",
        "video": "18-frame bedroom clip, box [210,350,400,550], object 1",
        "device_replay_scope": "Input -> SDPA -> Permute -> Reshape -> Gemm; PC-derived Q/K/V; no Selection/QKV projection/RoPE/FFN",
        "precision": "FP32 storage/arithmetic; packing layout false; cooperative matrix disabled for C0",
        "build": "HAP/CMake runner Debug, OHOS arm64-v8a; frozen ncnn static library Release, NCNN_VULKAN=ON, NCNN_SIMPLEVK=ON, NCNN_OPENMP=ON; no ncnn rebuild in P3.1",
        "baseline_nonfused_tail_byte_equivalent_after_source_parse": True,
        "spirv": "N/A: runtime-generated SPIR-V is not exposed by this build; embedded GLSL source bytes are not SPIR-V",
        "register_occupancy_spill": "N/A: no generic core-Vulkan query available",
        "selected_cases": selected,
    }
    (HERE / "control_audit.json").write_text(json.dumps(provenance, indent=2, ensure_ascii=False), encoding="utf-8")
    write_csv(HERE / "param_diff_summary.csv", list(param_rows[0]), param_rows)
    write_csv(HERE / "controlled_assets.csv", list(asset_rows[0]), asset_rows)

    jobs = []
    run_id = 0
    for case in CASES:
        for round_id in range(1, ROUNDS + 1):
            for pos, variant in enumerate(["baseline", "flash", "flash", "baseline"], 1):
                run_id += 1
                jobs.append({"name": f"{case}_{variant}", "case": case, "variant": variant,
                             "round": round_id, "abba_position": pos, "run": run_id,
                             "suite_run": "p3_1_controlled_20261127",
                             "files": json.loads((P3 / "device_models" / f"{case}_{variant}/files.json").read_text(encoding="utf-8"))})
    (HERE / "device_run.json").write_text(json.dumps({"run": "p3_1_controlled_20261127", "jobs": jobs}, indent=2), encoding="utf-8")
    print(json.dumps({"status": "PASS", "cases": CASES, "rounds": ROUNDS, "runs": len(jobs),
                      "checkpoint_sha256": sha(checkpoint), "param_diffs": 2, "asset_comparisons": len(asset_rows)}, indent=2))

if __name__ == "__main__":
    main()
