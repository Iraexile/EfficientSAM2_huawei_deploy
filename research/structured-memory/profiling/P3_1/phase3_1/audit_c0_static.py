"""Reproduce static C0 operation counts and frozen implementation fingerprints."""
from pathlib import Path
import hashlib, json, math, re
HERE = Path(__file__).resolve().parent
P3 = HERE.parent / "phase3"
ROOT = HERE.parents[3]

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

shader_path = P3 / "ncnn_src/src/layer/vulkan/shader/sdpa_fa_fp32.comp"
s = shader_path.read_text(encoding="utf-8")
# Explicit lexical counts in disjoint source regions, rather than an unqualified global count.
dot = s[s.index("[[dont_unroll]] for (uint k = 0; k < dot_tiles; k++)"):s.index("// Write exactly one 4x32 score tile")]
assert dot.count("barrier();") == 2
post = s[s.index("// Write exactly one 4x32 score tile"):]
assert post.count("barrier();") == 7  # two lexical reduction sites each execute six times.
assert s.count("barrier();") == 9  # 2 inside dot loop; 7 lexical sites after it.
per_tile = 8 * 2 + 1 + 1 + 6 + 1 + 1 + 6 + 1
assert per_tile == 33
cases = {}
for name, nk in [("dynamic_topk_f007_l0", 9240), ("dynamic_mtp_f007_l1", 14767)]:
    kt = math.ceil(nk / 32); padded = kt * 32; wgs = math.ceil(4096 / 4)
    q_float_loads = wgs * kt * 8 * 4 * 32
    k_float_loads = wgs * kt * 8 * 32 * 32
    v_float_loads = wgs * kt * 4 * 32 * 256
    cases[name] = {"Nk_valid": nk, "Nk_padded": padded, "kv_tiles_per_workgroup": kt, "dot_tiles_per_kv_tile": 8,
                   "query_workgroups": wgs, "shader_barriers_per_kv_tile": per_tile,
                   "static_shader_barrier_executions_per_workgroup": kt * per_tile,
                   "logical_Q_float_load_addresses": q_float_loads, "logical_K_float_load_addresses": k_float_loads,
                   "logical_V_float_load_addresses": v_float_loads,
                   "logical_QKV_load_address_bytes": 4 * (q_float_loads + k_float_loads + v_float_loads),
                   "theoretical_QK_plus_PV_flops_valid_Nk": 4 * 4096 * nk * 256,
                   "traffic_caveat": "logical instruction address counts, not cache/DRAM traffic; padded tails included in loads"}
assets = {
    "frozen_libncnn": {"path": str(P3 / "ncnn_build/src/libncnn.a"), "sha256": sha(P3 / "ncnn_build/src/libncnn.a")},
    "c0_glsl_source": {"path": str(shader_path), "sha256": sha(shader_path)},
    "isolated_sdpa_vulkan": {"path": str(P3 / "ncnn_src/src/layer/vulkan/sdpa_vulkan.cpp"), "sha256": sha(P3 / "ncnn_src/src/layer/vulkan/sdpa_vulkan.cpp")},
    "historical_sdpa_vulkan": {"path": str(ROOT / "pc/structured_memory/gpu_fine_profile/ncnn_source_20261020/src/src/layer/vulkan/sdpa_vulkan.cpp"), "sha256": sha(ROOT / "pc/structured_memory/gpu_fine_profile/ncnn_source_20261020/src/src/layer/vulkan/sdpa_vulkan.cpp")},
    "hap": {"path": str(ROOT / "entry/build/default/outputs/default/entry-default-signed.hap"), "sha256": sha(ROOT / "entry/build/default/outputs/default/entry-default-signed.hap")},
    "p31_runner": {"path": str(HERE / "gpu_fa_perf_graph.cpp"), "sha256": sha(HERE / "gpu_fa_perf_graph.cpp")},
}
out = {"status": "PASS", "shared_memory_declaration_bytes": 4 * (4 * 33 + 32 * 33 + 4 * 33 + 3 * 4 + 256),
       "shared_memory_note": "tmp_q,tmp_k,tmp_s,tmp_scratch,row_max,row_sum,correction; source declaration accounting",
       "register_count": "N/A", "occupancy": "N/A", "spill": "N/A", "runtime_spirv": "N/A",
       "baseline_mapping": {"local_size": [8,8,1], "outputs_per_thread": [4,4], "K_unroll": 8,
                            "QK_dispatch_workgroups": "ceil(Nk/4)*ceil(Nq/4)*heads", "QKV_dispatch_workgroups": "ceil(256/4)*ceil(Nq/4)*heads",
                            "source": str(P3 / "ncnn_src/src/layer/vulkan/shader/sdpa_cross.comp")},
       "cases": cases, "frozen_assets": assets}
(HERE / "c0_static_audit.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps({"status": "PASS", "barriers_per_tile": per_tile, "shared_bytes": out["shared_memory_declaration_bytes"],
                  "cases": {k: {"tiles": v["kv_tiles_per_workgroup"], "barriers_per_wg": v["static_shader_barrier_executions_per_workgroup"]} for k,v in cases.items()}}, indent=2))
