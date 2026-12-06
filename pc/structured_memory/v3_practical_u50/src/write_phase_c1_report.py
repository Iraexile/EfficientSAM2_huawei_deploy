"""Write the Phase C.1 root-cause report from validated machine-readable evidence."""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def load(relative):
    return json.loads((ROOT / relative).read_text(encoding="utf-8"))


def sci(value):
    return "—" if value is None else f"{float(value):.6e}"


def main():
    strict = load("results/phase_c1/strict_validation.json")
    c0 = load("results/phase_c1/analysis_video_c1_c0_none.json")
    c2 = load("results/phase_c1/analysis_video_c1_c2_none.json")
    frozen = load("results/phase_c1/frozen_same_input_memory_encoder.json")
    reference = load("results/phase_c1/reference_consistency.json")
    memory_ref = load("results/phase_c1/video/e0_memory_encoder_fp32_reference.json")
    ulp = load("results/phase_c1/f0_ulp_intervention.json")
    regression = load("results/phase_c1/regression_checks.json")
    phase_c = load("results/phase_c/analysis.json")
    if any(row["id_source"] != "native_returned_ids" for row in c2["smr_records"]):
        raise RuntimeError("Final C2 SMR analysis must use actual returned native IDs, not score-derived IDs")
    lines = [
        "# V3-MVP05 Phase C.1：Native Causal Root Cause", "",
        "## 1. 验收决策", "",
        f"**最终无注入 C2 原生因果门：{strict['status']}。** 证据完整性验收为 `{strict['evidence_validation']}`，"
        "二者独立记录；失败是数值验收结果，不是证据缺失。", "",
        f"- 全程 C0：`{c0['final_line']}`。",
        f"- 最终 C2：`{c2['final_line']}`。",
        "- 最终 C2 沿用 Phase C 预登记 Smoke：F1–F6 以 C0 建立因果状态，F7 执行在线 C2；新增对照才是八帧全程 C0。",
        f"- 最早失败检查：`{strict['first_c0_failure']}`。",
        "- 浮点门保持 `atol=rtol=1e-4`，整数 IDs 要求精确一致；没有参考注入进入最终验收。",
        "- C.1 新增每帧 Bank bit-pattern 检查用于定位，C0 的 57 项与旧 Phase C 的 50 项不能直接当作同一检查集比较。"
        f"旧 Phase C 与 C0 在 F1–F6 的 {strict['f01_f06_common_check_count']} 个共同检查通过／失败结果完全一致。", "",
        f"Phase C 四层在线性能主判据仍为 **PASS**，合并延迟降低 **{phase_c['overall_latency_reduction_percent']:.3f}%**；"
        "Phase C 严格验收 FAIL 与历史 Phase A FAIL 均保留。", "",
        "## 2. 全程 E0 对照与参考一致性", "",
        "独立 PyTorch E0 参考覆盖 dog-agility F0–F7，只使用首帧 GT。事件中的 `original_path=true`，"
        "并未在 E0 中执行 C2。F0–F6 的 Mask、Score、curr、curr_pos、Memory、Memory Position、MA 和因果 BF16 Bank "
        "与原 Phase C 共同参考逐元素 bitwise 一致；F7 的 curr／curr_pos／Memory／Memory Position 也 bitwise 一致。", "",
        f"参考审计：`status={reference['status']}`，"
        f"`f0_f6_all_common_tensors_bitwise_equal={reference['f0_f6_all_common_tensors_bitwise_equal']}`，"
        f"`f7_pre_ma_inputs_bitwise_equal={reference['f7_pre_ma_inputs_bitwise_equal']}`。"
        "F00 的 fpn2／obj_ptr 复用已验证相同的共同 E0 首帧特征，并非新 capture 自动生成。", "",
        f"八帧 FP32 Memory Encoder 参考均通过 ORT，对拍最大误差范围为 "
        f"{min(row['ort_check']['max_absolute_error'] for row in memory_ref['records']):.6e}–"
        f"{max(row['ort_check']['max_absolute_error'] for row in memory_ref['records']):.6e}；"
        "其 RNE BF16 结果均与原因果 Bank 精确一致。", "",
        "因此旧 F1–F6 失败已在无 V3 在线选择的 E0 路径出现，不能归因于 U50-S64-P1。", "",
        "## 3. BF16 与 Memory Bank 根因", "",
        "| 帧 | 原生 FP32 max abs | FP32 violations | Bank bit 差异 | 差异元素中点距离中位数 |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in c0["bf16_records"]:
        lines.append(f"| F{row['frame']:02d} | {sci(row['raw_fp32']['max_absolute_error'])} | "
                     f"{row['raw_fp32']['violations']} | {row['bank_bit_differences']} | "
                     f"{sci(row['mismatch_reference_midpoint_distance']['median'])} |")
    lines += ["",
        "这些差异不是单个异常点。原生 C++ 与 NumPy 都使用标准 RNE："
        "`bits += 0x7FFF + ((bits >> 16) & 1); bits &= 0xFFFF0000`。"
        "小 FP32 差异跨过 BF16 中点后，存储值跳变一个 BF16 ULP；不能据此断言 BF16Round 实现错误。", "",
        "### 3.1 相同冻结输入下的 PyTorch／ORT／MindSpore Lite", "",
        "额外 Predict 只读取冻结输入并回传诊断，不替换因果 Bank、不改变后续帧，也不具备最终验收资格。", "",
        "| 帧 | MSL−PyTorch FP32 max abs | violations | MSL−ORT max abs | MSL/PyTorch Bank bit 差异 |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in frozen["records"]:
        lines.append(f"| F{row['frame']:02d} | {sci(row['msl_vs_pytorch_fp32']['max_absolute_error'])} | "
                     f"{row['msl_vs_pytorch_fp32']['violations']} | {sci(row['msl_vs_ort_fp32']['max_absolute_error'])} | "
                     f"{row['bank_bit_differences']['msl_vs_pytorch']} |")
    special = frozen["f0_midpoint_element"]
    lines += ["", "F0 争议元素为 NCHW `(0,43,31,30)`，即 token 2014、channel 43。", "",
              f"PyTorch 参考绝对值低于 BF16 中点 `{sci(abs(special['pytorch_signed_midpoint_distance']))}`。", "",
              "| 输入／执行 | FP32 raw | raw bits | RNE BF16 | BF16 bits |", "|---|---:|---|---:|---|"]
    for name, value in special["values"].items():
        lines.append(f"| `{name}` | {value['raw']:.17g} | `{value['raw_bits']}` | {value['bf16']:.17g} | `{value['bf16_bits']}` |")
    lines += ["",
        f"ORT 使用真机实际因果输入重放后，与真机 MSL 的最大误差为 "
        f"{sci(special['native_causal_msl_vs_ort_same_actual_input']['max_absolute_error'])}；"
        f"真机实际输入与冻结参考输入的 pix_feat 最大差为 "
        f"{sci(special['native_causal_input_vs_frozen_reference']['pix_feat']['max_absolute_error'])}，"
        f"Mask 最大差为 {sci(special['native_causal_input_vs_frozen_reference']['mask']['max_absolute_error'])}，"
        f"Score 最大差为 {sci(special['native_causal_input_vs_frozen_reference']['score']['max_absolute_error'])}。", "",
        "该关键元素在冻结参考输入下的 PyTorch／ORT／MSL 输出全部为 BF16 2.25；"
        "换成真机实际因果输入后，ORT／MSL 全部变为 2.265625。Mask／Score bitwise 相同而 pix_feat 存在小 FP32 差异，"
        "因此这个特定中点翻转首先由 Image Encoder 特征差异触发，而不是 BF16Round 或 Memory Encoder 单独算错。", "",
        f"另一方面，冻结输入下 MSL／PyTorch 每帧仍有 "
        f"{min(row['bank_bit_differences']['msl_vs_pytorch'] for row in frozen['records'])}–"
        f"{max(row['bank_bit_differences']['msl_vs_pytorch'] for row in frozen['records'])} 个 Bank bit 差异，"
        "说明其他元素还受到 Memory Encoder 后端数值差异影响。两类机制均保留，不用单元素结论覆盖全 Tensor。", "",
        "### 3.2 单 ULP 干预", "",
        f"仅将 F1 四层 Memory 中上述 F0 元素从 2.25 改为 2.265625：ORT baseline max abs="
        f"{sci(ulp['baseline_max_absolute_error'])}，干预后={sci(ulp['intervention_max_absolute_error'])}。"
        f"最大误差 flat index={ulp['intervention_flat_index']}（Query 1939、Channel 162），与真机相同；"
        f"真机最大误差为 {sci(ulp['phase_c_native_max_absolute_error'])}，两者幅度仅差 "
        f"{sci(ulp['absolute_max_error_difference_from_native'])}。", "",
        "一个边界翻转足以复现 F1 主要 MA 误差的位置和幅度，但不代表它解释全部 Bank 元素或所有后续帧。"
        "Memory Position、显式 FIFO 帧索引和 E0 的 F7 SMR IDs 均通过，不支持把主要误差归因于位置编码或 FIFO 排列。", "",
        "## 4. F7 SMR Top-K 敏感性", "",
        "C0 的 F7 四层 SMR IDs 均由原生检查报告 `different=0`。C2 使用实际回传的 native IDs；"
        "Score 是由同一导出图新增的 Mass 输出，其 PyTorch 图参考不是独立 Runtime 的 Mass 输出，独立 Runtime 直接约束 IDs 和 MA。", "",
        "| Mode／Layer | Score max abs | Score violations | Native ID 差异 | Recall@204 | Jaccard | 参考 Top204−205 gap | 替换参考 Mass 比例 | Spearman |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode, analysis in (("C0", c0), ("C2", c2)):
        for row in analysis["smr_records"]:
            lines.append(f"| {mode} L{row['layer']} | {sci(row['score_error']['max_absolute_error'])} | "
                         f"{row['score_error']['violations']} | {row['reported_positional_differences']} | "
                         f"{row['recall_at_204']:.6f} | {row['jaccard_at_204']:.6f} | "
                         f"{sci(row['reference_boundary_gap'])} | {sci(row['replaced_reference_mass_fraction'])} | "
                         f"{row['rank_spearman']:.9f} |")
    c2_l1 = c2["smr_records"][1]
    lines += ["",
        f"C2 Layer 1 原生返回 IDs 与对实际 Mass 做稳定 argsort 的结果一致："
        f"`{c2_l1['native_ids_match_stable_derivation']}`；参考／原生阈值同分数分别为 "
        f"{c2_l1['reference_scores_at_threshold']}／{c2_l1['native_scores_at_threshold']}。"
        f"替换／插入集合各 {c2_l1['replaced_count']}／{c2_l1['inserted_count']} 个，完整 IDs 和 Mass 保留在分析 JSON。", "",
        "结合 Score 误差、边界间隔和实际 IDs，可区分浮点排名敏感性与排序实现错误；没有把 positional differences "
        "直接当作集合替换数，也没有仅凭 Score 反推冒充 native IDs。", "",
        "F7 SMR 在当帧 MA 之后写入 FIFO，因此当前帧 Mask／Memory 失败不能归因于它自身的 FIFO 更新。"
        "冻结片段在 F7 结束，没有 F8；可确认的后续状态影响仅是 F7 FIFO 条目的上述 ID 替换，"
        "后续帧 Mask／Memory 影响未被本实验测量，也不通过延长视频或事后添加帧补做。", "",
        "## 5. 修复、回归与停止决定", "",
        "只修复了测试基础设施的 `native_mode.txt` CRLF 解析／写入，并修复诊断回传列表；这些修改不改变数值路径。"
        "未实施 midpoint clamp、参考值写回、容差放宽、采样／预算变化或新 Kernel，因为没有证据支持这些作为正确性修复。", "",
        f"离线回归为 `{regression['status']}`：默认 C0／C2 输出契约、RNE 边界、ID 升序映射和诊断隔离全部通过。"
        "F7 C0／C2 新诊断图均通过 ORT；正式 Phase C 四层 MA 性能图和关键路径未改，保留既有性能证据，不重复无关 ABBA。", "",
        f"最终无注入 C2 仍为 **{strict['status']}**，按预登记停止规则提交根因和误差传播证据并暂停审核。"
        "八帧 wall time 仅是本 Smoke 边界，不与四层 ModelPredict 或完整 DAVIS E2E 混报；未新增全量质量实验或图表。", "",
    ]
    output = ROOT / "MVP05_PHASE_C1_NATIVE_CAUSAL_ROOT_CAUSE.md"
    output.write_text("\n".join(lines), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
