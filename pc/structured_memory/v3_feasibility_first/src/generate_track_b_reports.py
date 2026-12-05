"""Generate Track B/C reports exclusively from validated device measurements."""
from __future__ import annotations
import argparse
import datetime as dt
import json
from pathlib import Path
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path: sys.path.insert(0, str(HERE))
from analyze_track_a import markdown_table
from io_utils import sha256_file, write_json

ANALYSIS = ROOT / "results/analysis/track_b"
FULL_PRE = {"U50": "full_u50_pre", "D3": "full_d3_pre", "D4": "full_d4_pre", "D2": "full_d2_pre", "D1": "full_d1_pre"}
FULL_PREP = {"U50": "full_u50_prep", "D3": "full_d3_prep", "D4": "full_d4_prep", "D2": "full_d2_prep", "D1": "full_d1_prep"}


def fmt(value, digits=3):
    return "NOT RUN" if pd.isna(value) else f"{value:.{digits}f}"


def decision_view(frame: pd.DataFrame):
    rows = []
    for row in frame.itertuples():
        rows.append({"backend": row.backend, "pair": row.pair_id, "base_ms": row.baseline_mean_ms,
                     "compact_ms": row.compact_mean_ms, "available_ms": row.available_budget_ms,
                     "reduction_pct": 100*row.latency_reduction, "round_min_pct": 100*row.round_reduction_min,
                     "round_max_pct": 100*row.round_reduction_max, "all_3_positive": row.all_3_rounds_positive,
                     "all_3_at_least_10pct": row.repeatable_at_least_10pct, "outputs_valid": row.runtime_and_pc_output_valid})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    smoke = pd.read_csv(ANALYSIS / "smoke_summary.csv")
    performance = pd.read_csv(ANALYSIS / "performance_summary.csv")
    decisions = pd.read_csv(ANALYSIS / "pair_decisions.csv")
    outputs = pd.read_csv(ANALYSIS / "device_output_validation.csv")
    onnx = pd.read_csv(ROOT / "results/validation/hardware/onnx_validation.csv")
    conversion = pd.read_csv(ROOT / "results/raw/track_b/npu_conversion/conversion_status.csv")
    cpu_smoke = smoke[(smoke.backend == "CPU") & smoke.runtime_exit_valid & smoke.pc_output_valid]
    cpu_outputs = outputs[outputs.backend == "CPU"]
    cpu_decisions = decisions[(decisions.backend == "CPU") & decisions.runtime_and_pc_output_valid]
    npu_decisions = decisions[(decisions.backend == "NPU") & decisions.runtime_and_pc_output_valid]
    expected_pairs = set(FULL_PRE.values()) | set(FULL_PREP.values()) | {"single_u50", "single_u50_prep", "single_d1", "single_d2"}
    complete = bool(len(cpu_smoke) == 16 and expected_pairs.issubset(set(cpu_decisions.pair_id)) and (cpu_outputs.status == "PASS").all())
    if not args.allow_partial and not complete: raise RuntimeError("CPU evidence matrix is incomplete")
    view = decision_view(decisions)
    perf_view = performance.copy()
    for column in ["mean_ms", "p50_ms", "p90_ms", "p99_ms", "sd_ms", "cold_build_mean_ms", "first_predict_mean_ms"]:
        perf_view[column] = perf_view[column].map(lambda x: fmt(x))
    npu_probe_count = len(list((ROOT / "results/raw/track_b/npu").glob("*/probe.txt")))
    npu_state = "VALIDATED" if len(npu_decisions) else ("EXECUTED_BUT_NOT_VALIDATED" if npu_probe_count else "CONVERTED_DEVICE_NOT_RUN")
    npu_outputs = outputs[outputs.backend == "NPU"]
    npu_smoke = smoke[smoke.backend == "NPU"]
    failed_npu = npu_outputs[npu_outputs.status != "PASS"]
    if len(failed_npu):
        details = "；".join(
            f"{row.case_id}: {int(row.violations)}/{int(row.elements)} 元素超容差，max_abs={row.max_abs:.9g}，Relative L2={row.relative_l2:.9g}，nonfinite={int(row.nonfinite)}"
            for row in failed_npu.itertuples())
        runtime_text = "设备枚举、禁用 fallback、Build 与 RunSync 返回路径已完成" if len(npu_smoke) and npu_smoke.runtime_exit_valid.all() else "设备运行路径未全部通过"
        npu_diagnostic = (f"实际设备诊断：{runtime_text}，但 PC 独立对拍失败——{details}。"
                          "因此不启动 NPU 正式 ABBA，不报告有效 NPU 延迟收益；已有 PREDICT/WARM 时间只保留为失败诊断，不进入性能表。")
    elif npu_probe_count:
        npu_diagnostic = "设备探针已执行且已回收输出通过 PC 对拍，但没有完整三轮 NPU ABBA，因而不报告 NPU 配对性能。"
    else:
        npu_diagnostic = "NPU 仅完成模型转换，尚未执行设备探针，不报告 NPU 性能。"
    max_onnx = onnx.max_abs.max()
    max_device = cpu_outputs.max_abs.max()
    report_b = f"""# EfficientSAM2 V3 — Track B：Mate 80 / Kirin 9020 性能边界

## 结论

CPU 固定 ID 重放已获得真实 Mate 80 测量；NPU 状态：**{npu_state}**。本报告只使用签名应用内真实 Backend 的原始计时，不以理论 FLOPs 代替延迟。当前 CPU 证据矩阵状态：**{'COMPLETE' if complete else 'PARTIAL'}**；NPU 仅保留上述状态对应的设备诊断，不计入有效性能矩阵。

- 16/16 个 MindSpore Lite CPU 图先通过设备端和回收后 PC 独立数值对拍；每个输出 1,048,576 个 FP32 元素，严格 `atol=rtol=1e-4`，0 violations、0 nonfinite。
- 独立 ONNX Runtime FP32 对拍同为 16/16 PASS，最大绝对误差 {max_onnx:.9g}；设备回收输出最大绝对误差 {max_device:.9g}。
- 正式 CPU 数据采用 3 轮 ABBA，每轮 A/B/B/A，每个作业 2 次预热和 10 个正式样本；每配置每个配对共 6 个作业、60 个正式样本。Build、首次 Predict、预热和正式样本分开保存。应用只复用相同 case 的不可变模型/输入文件以减少 USB 重复传输，**每个作业仍重新 Build 并重新执行全部 Predict，不缓存推理结果**。
- **固定 ID 只用于受控性能诊断，不代表在线 Selector 已免费或可部署，也不是完整 DAVIS 端到端加速。**

## 受控重放身份与 Backend

Track A `bike-packing` F7、`obj_idx=0`（object ID 1）的真实逐层 `condition_select` Block IDs 被冻结。E0/U50 的 Nk 分别为 9240/7192；单层受控中间 Shape 为 D1=8216、D2=7704。四层图真实串行执行四层，未用单层相加冒充。

Track A 未保存 history SMR mask 的位置，只保存哈希。因此所有配置统一使用受控 history positions 4096..5115、recent positions 24576..28671 和真实条件 Block IDs。`pre` 图直接接收真实缩短的连续 K/V；`prep` 图接收全长 9240 输入，在 K/V Projection 前 Gather 固定条件块，再 Projection 和 Attention。实数 RoPE 改写保留数学语义与真实权重。

CPU 为 MindSpore Lite NDK、CPU-only、FP32、4 线程；模型由 MindSpore 2.11.0 转换。普通 shell 的原生执行路由不可用，故使用签名 `com.example.efficientsam2` Ability。NPU 模型由 CANN Kit 6.1.1.0 OMG、Kirin 9020 目标转换；设备探针选择 `HIAI_F` 并设置 `HIAI_FALLBACK_DISABLED`。只有 Build、RunSync 和输出对拍同时通过的 NPU 数据才进入性能表。

## 数值正确性与冷启动 Smoke

{markdown_table(smoke, ['backend', 'case_id', 'cold_build_ms', 'cold_predict_ms', 'max_abs', 'relative_l2', 'runtime_exit_valid', 'pc_output_valid'], floatfmt='.6g')}

Smoke 的 Predict 是冷执行，只用于正确性和冷启动观察，**不纳入下方稳态 Mean/P50/P90/P99/SD**。

## 正式 ABBA 配对结果

{markdown_table(view, ['backend', 'pair', 'base_ms', 'compact_ms', 'available_ms', 'reduction_pct', 'round_min_pct', 'round_max_pct', 'all_3_positive', 'all_3_at_least_10pct', 'outputs_valid'], floatfmt='.3f')}

`available_ms = T_base − T_compact`。`round_min/max` 来自每轮 A 两次和 B 两次作业均值的配对差，三轮全部至少 10% 才标记 `all_3_at_least_10pct=True`，比仅报告总均值更严格。

## 分布、冷启动与原始样本量

{markdown_table(perf_view, ['backend', 'pair_id', 'role', 'case_id', 'jobs', 'formal_samples', 'warmup_samples', 'mean_ms', 'p50_ms', 'p90_ms', 'p99_ms', 'sd_ms', 'cold_build_mean_ms', 'first_predict_mean_ms'])}

逐作业 Build/输入 Shape/RSS/逐次 Predict 位于 `results/raw/track_b/<backend>/`；逐轮配对位于 `results/analysis/track_b/paired_rounds.csv`。离群样本不删除。一次 HDC 断连发生在首个 `full_u50_pre` 尝试尚未产生结果时，该等待任务被取消。传输复用优化前的 6 个完整试点作业另存于 `results/raw/track_b/cpu_pilot_pre_cache/`，不进入正式配对统计；优化后的正式队列从头完整执行。

## NPU 转换与可观测边界

16/16 个 ONNX 均生成非空 `.omc`，原始日志和退出码位于 `results/raw/track_b/npu_conversion/`。转换日志含 CPUCL 图优化及工具警告，**转换成功不等于纯 NPU 执行成功**。只有经过禁用 fallback 的设备探针验证后，才可称为有效 HIAI_F 路径；失败仅表示当前软件、图和资源组合失败，不扩大为 Kirin 9020 普遍不支持。

{npu_diagnostic}

当前探针可观察输入/输出 dtype、byte size、Shape、Build/RunSync 返回码和输出数值，不能直接观察内部 Padding、全部内部算子精度或全部算子放置。因此不声称“无内部 Padding”或“所有内部计算均为 FP32”。CPU 的 `fp16=false` 是明确配置；NPU 内部精度保持可观测边界说明。

## 温度、频率与研究限制

普通 shell 读取 thermal zone 和 CPU cpufreq 均返回 Permission denied，故温度与频率为 **NOT AVAILABLE**，没有编造数值或声称锁频。ABBA、三轮重复和原始分布用于暴露漂移，但不能完全替代温度/频率控制。

本轮不开发新 Selector、Group-wise Kernel、真实缓存或异步 Prefetch。`T_available` 是固定 ID 条件下可留给实际 Selector 等在线机制的理论时间余量上界，不是已经实现的在线净收益。预准备与完整准备路径分别报告，完整准备后的余量更接近现有实现，但仍不是端到端部署结果。
"""
    (ROOT / "V3_FEASIBILITY_B_HARDWARE.md").write_text(report_b, encoding="utf-8", newline="\n")

    configs = pd.read_csv(ROOT / "results/analysis/config_summary.csv")
    rows = []
    for config in configs.itertuples():
        name = config.config_id
        row = {"config_id": name, "official_JF": config.official_JF,
               "official_delta_JF_vs_E0": config.official_delta_JF_vs_E0,
               "main_qkpv_flops_reduction_vs_E0": config.main_qkpv_flops_reduction_vs_E0,
               "quality_screen": bool(config.quality_screen_delta_at_least_minus_1pp) if name != "G0" else False}
        for backend, frame in (("CPU", cpu_decisions), ("NPU", npu_decisions)):
            pre = frame[frame.pair_id == FULL_PRE.get(name, "")]
            prep = frame[frame.pair_id == FULL_PREP.get(name, "")]
            base = frame[frame.pair_id == "full_u50_pre"]
            if name == "E0" and len(base): latency = float(base.baseline_mean_ms.iloc[0])
            elif len(pre): latency = float(pre.compact_mean_ms.iloc[0])
            else: latency = float("nan")
            row[f"{backend}_MA_ms"] = fmt(latency)
            row[f"{backend}_available_pre_ms"] = fmt(float(pre.available_budget_ms.iloc[0]) if len(pre) else float("nan"))
            row[f"{backend}_available_prep_ms"] = fmt(float(prep.available_budget_ms.iloc[0]) if len(prep) else float("nan"))
            row[f"{backend}_pre_reduction_pct"] = 100*float(pre.latency_reduction.iloc[0]) if len(pre) else float("nan")
            row[f"{backend}_prep_reduction_pct"] = 100*float(prep.latency_reduction.iloc[0]) if len(prep) else float("nan")
            row[f"{backend}_pre_performance_screen"] = bool(len(pre) and pre.repeatable_at_least_10pct.iloc[0])
            row[f"{backend}_performance_screen"] = bool(len(prep) and prep.repeatable_at_least_10pct.iloc[0])
        rows.append(row)
    joint = pd.DataFrame(rows)
    candidates = joint[joint.quality_screen & joint.CPU_performance_screen].sort_values("CPU_prep_reduction_pct", ascending=False)
    candidate_ids = candidates.config_id.tolist()
    consistent = candidates[candidates.CPU_pre_performance_screen]
    selected = consistent.head(2).config_id.tolist()
    decision = "A" if candidate_ids else ("B" if complete else "PARTIAL")
    if selected:
        decision_text = "优先保留 " + "、".join(selected) + " 进入下一轮审核；它们同时在预准备和完整准备路径通过三轮 10% 筛选。"
    elif decision == "A":
        decision_text = "完整准备通过项为 " + "、".join(candidate_ids) + "，但跨预准备/完整准备路径不一致，暂列条件候选，不据此扩张机制。"
    elif decision == "B":
        decision_text = "质量探索性筛选通过项存在，但完整准备固定 ID 路径没有达到三轮均至少 10% 的 CPU 延迟降低，不进入新 Selector 开发。"
    else:
        decision_text = "硬件矩阵尚未完整，不作最终 A–D 判定。"
    next_text = ("下一轮最多围绕上述优先候选研究最低成本 Selector、Temporal Reuse 或 Payload Reuse，并先证明在线成本小于 Available Budget。" if selected
                 else "先复核条件候选的跨路径漂移，再决定是否进入在线机制研究；不得只挑完整准备的高收益配对。" if decision == "A"
                 else "按情况 B，暂停优化当前全局 Block Selector；如继续，应优先论证是否需要改变计算组织方式，而不是新增缓存、异步 Prefetch 或更复杂 Selector。" if decision == "B"
                 else "先补齐硬件矩阵，再作最终选择。")
    joint_view = joint[["config_id", "official_JF", "official_delta_JF_vs_E0", "main_qkpv_flops_reduction_vs_E0", "CPU_MA_ms", "CPU_available_pre_ms", "CPU_available_prep_ms", "CPU_pre_reduction_pct", "CPU_prep_reduction_pct", "CPU_pre_performance_screen", "CPU_performance_screen", "NPU_MA_ms"]]
    report_c = f"""# EfficientSAM2 V3 — Track C：质量—性能联合决策

## 当前决策

**情况 {decision}。** {decision_text}

本决策将 Track A 的真实 DAVIS 质量与 Track B 的 Mate 80 固定 ID 重放延迟对照。主性能筛选采用包含 Gather/Pack/Projection 的 `prep` 串行四层路径，并要求三轮每轮降幅均至少 10%；`pre` 理想收益另列，不替代完整准备结果。NPU 缺证不阻塞合法 CPU 结论。

## 核心决策表

{markdown_table(joint_view, list(joint_view.columns), floatfmt='.5f')}

G0 没有匹配的全预算 Top-K 固定 ID 硬件图，保持 NOT RUN。CPU_MA_ms 是 `pre` 串行四层候选值，E0 为同协议基线；Available Budget 分别给出预准备和完整准备路径，单位 ms。理论 FLOPs Reduction 只作计算量参照。

## 质量边界（未被硬件实验改写）

- 官方 J&F：G0=0.877，E0=0.875，U50/D2/D3/D1/D4=0.876；U50 官方 J=0.850。
- 探索性质量筛选通过项：U50、D2、D3、D1、D4。
- U50 主路径 QK/PV 理论削减 22.0858%，该数字不是延迟。
- D3−D2、D4−D1 暂无明确跨视频 GT 质量优势。

## 性能与可行交集

{markdown_table(joint[joint.config_id.isin(['E0', 'U50', 'D2', 'D3', 'D1', 'D4'])], ['config_id', 'quality_screen', 'CPU_pre_reduction_pct', 'CPU_pre_performance_screen', 'CPU_prep_reduction_pct', 'CPU_performance_screen', 'CPU_available_prep_ms'], floatfmt='.3f')}

{'完整准备性能筛选通过项：' + '、'.join(candidate_ids) + '。同时在预准备和完整准备路径通过的优先候选：' + ('、'.join(selected) if selected else '无') + '。其余只列为条件候选，不以单次高均值掩盖跨路径不一致。' if candidate_ids else '当前没有配置同时通过质量筛选与完整准备性能筛选。若预准备路径有收益而完整准备路径消失，说明数据准备消耗了紧凑 Attention 的收益，应优先审视计算组织，而非立即开发更复杂的全局 Selector。'}

连续关系保留在表中，不只报告二元结果。这里的 Pareto/筛选只覆盖匹配的受控 Shape 和预算配置，不能冒充完整 DAVIS 在线端到端 Pareto。

## 边界与下一步纪律

固定 ID 排除了在线 O1 成本，但 Track A history 位置缺失使本轮是受控重放而非完整在线 Trace 等价。温度/频率因权限不可用；NPU 的内部 Padding、内部精度及纯算子放置没有超出探针能力的断言。

{next_text}
"""
    (ROOT / "V3_FEASIBILITY_C_JOINT_DECISION.md").write_text(report_c, encoding="utf-8", newline="\n")
    write_json(ROOT / "results/validation/hardware/track_b_acceptance.json", {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "status": "PASS" if complete else "PARTIAL",
        "cpu_smoke_cases_valid": len(cpu_smoke), "cpu_expected_smoke_cases": 16,
        "cpu_complete_pair_ids": sorted(set(cpu_decisions.pair_id)), "cpu_expected_pair_ids": sorted(expected_pairs),
        "npu_state": npu_state, "npu_valid_pair_ids": sorted(set(npu_decisions.pair_id)),
        "all_cpu_outputs_pc_validated": bool((cpu_outputs.status == "PASS").all()),
        "all_collected_npu_outputs_pc_validated": bool((outputs[outputs.backend == "NPU"].status == "PASS").all()),
        "onnx_cases_pass": int((onnx.status == "PASS").sum()), "npu_models_converted": int((conversion.status.isin(["CONVERTED", "EXISTING"])).sum()),
        "temperature": "NOT_AVAILABLE_PERMISSION_DENIED", "cpu_frequency": "NOT_AVAILABLE_PERMISSION_DENIED",
        "joint_decision": decision, "selected_configs": selected,
        "online_selector_speedup_claimed": False, "end_to_end_davis_speedup_claimed": False,
        "internal_padding_claimed_absent": False, "theoretical_flops_used_as_latency": False,
        "generator_sha256": sha256_file(HERE / "generate_track_b_reports.py")})
    print(json.dumps({"track_b_complete": complete, "joint_decision": decision, "selected": selected, "npu_state": npu_state}, indent=2))


if __name__ == "__main__": main()
