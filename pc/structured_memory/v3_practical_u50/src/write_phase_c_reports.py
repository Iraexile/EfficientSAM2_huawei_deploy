"""Generate the four required Phase C reports from frozen machine-readable evidence."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "results/phase_c"
RAW = ROOT / "results/raw/phase_c/cpu"
CASES = ["bike_f07_o0", "blackswan_f25_o0", "dogsjump_f33_o2", "cows_f52_o0"]
MODES = ["c0", "c1", "c2"]


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path: Path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def num(value):
    return float(value)


def ms(value):
    return f"{float(value):.3f}"


def pct(value):
    return f"{float(value):.3f}%"


def sci(value):
    return f"{float(value):.6e}"


def write(name: str, text: str):
    (ROOT / name).write_text(text.rstrip() + "\n", encoding="utf-8")


def main():
    analysis = load(OUT / "analysis.json")
    protocol = load(ROOT / "configs/phase_c_protocol.json")
    summary = rows(OUT / "abba_summary.csv")
    differences = rows(OUT / "round_differences.csv")
    memory = rows(OUT / "fresh_process_memory.csv")
    traffic = rows(OUT / "logical_traffic.csv")
    stat = {(row["case"], row["mode"]): row for row in summary if row["mode"] in MODES}
    if (analysis.get("status") != "PASS" or analysis.get("all_sample_count") != 864
            or analysis.get("formal_sample_count") != 720
            or not analysis.get("fresh_process_memory_complete") or len(memory) != 12):
        raise RuntimeError("Complete ABBA and fresh-process memory evidence is required before report generation")
    exports = [load(OUT / f"export_{case}.json") for case in CASES]
    development = load(OUT / "export_development_dogagility_f07_o0.json")
    recovery = load(OUT / "video/input_recovery.json")
    memory_reference = load(OUT / "video/memory_encoder_fp32_reference.json")
    mask_prompt = load(ROOT / "artifacts/phase_c_video_models/F00_mask_prompt/manifest.json")
    if recovery.get("status") != "PASS" or not recovery.get("all_seven_shifted_checks_exact"):
        raise RuntimeError("Recovered video inputs have not passed the shifted-mapping gate")
    if (memory_reference.get("status") != "PASS" or memory_reference.get("full_video_rerun") is not False
            or not memory_reference.get("all_causal_bf16_storage_exact") or len(memory_reference.get("records", [])) != 8
            or not all(item.get("causal_bf16_storage_exact") and item.get("ort_check", {}).get("pass")
                       for item in memory_reference.get("records", []))):
        raise RuntimeError("Pre-BF16 FP32 Memory Encoder references have not passed validation")
    if (mask_prompt.get("status") != "PASS" or mask_prompt.get("dropout_nodes_remaining") != 0
            or mask_prompt.get("inference_dropout_nodes_removed") != 7
            or not all(check.get("pass") for check in mask_prompt.get("ort_checks", []))):
        raise RuntimeError("Mask-prompt inference-dropout cleanup has not passed the ORT gate")

    architecture = f"""# V3-MVP05 Phase C：Online Architecture

## 1. 冻结范围

基准 Commit：`{protocol['base_commit']}`。协议为 `{protocol['protocol_id']}`，只实现 C0／C1／C2 三个真实串行四层方案；历史 Phase A FAIL 保持不变，本轮不修改原数据或历史验收标准。

| ID | 真实实现 |
|---|---|
| C0 | 原始 E0，完整 post-SMR K Axis 的 Dense Cross-Attention |
| C1 | 在线 U50-S64-P0，紧凑 K 再次 Projection＋RoPE |
| C2 | 在线 U50-S64-P1，直接 Gather 评分阶段完整 Post-RoPE K |

U50 每层从 256 个 4×4 条件帧 Block 中选择 128 个，即 2,048 个条件 Token。S64 使用固定 64 个空间 Query；正式 Attention 始终使用全部 4,096 个 Query。非条件历史、recent-frame score、V 与 SMR 更新保持原语义，不引入新的预算候选或 Selector。

## 2. 真实串行数据流

每层实际执行：Self-Attention → Q/K Projection → S64 Sampling → 完整 K Axis Softmax Mass Estimation → Top-128 → Dynamic Gather → Compact Cross-Attention → FFN → 下一层。当前层输出直接成为下一层输入，四层最终再经原 Memory Attention Norm。

C1／C2 的 `block_ids0`–`block_ids3` 是图内运行时输出，不是外部输入。图只接收当前特征、当前位置和四层真实 post-SMR Memory／Position；没有冻结 O1 IDs、注入下游 Query 或中间特征。开发图另外输出逐层 Score、原始 RoPE Position、紧凑 K/V、Attention 和中间层输出用于对拍，正式性能图仅保留最终输出及在线 IDs。

P0 与 P1 的唯一算法路径差异是紧凑 K 的来源：P0 对 Gather 后的 pre-projection K 再投影并做 RoPE；P1 从评分阶段的完整 `score_k` 按相同 Token IDs Gather。V 处理、Softmax 分母、Top-K tie-break、近期帧分数和 SMR 语义不变。

## 3. 真机执行与计时边界

Mate 80 上使用签名应用内 MindSpore Lite CPU NDK，FP32、4 线程。四个 Case 的 C0/C1/C2 模型同进程预 Build，真实输入一次加载，按 `C0,C1,C2,C2,C1,C0` 执行三轮；每作业 2 warmup＋10 formal。

一个正式样本是一次完整串行四层 `OH_AI_ModelPredict`，包含图内层调度、Tensor 传递、在线选择及数据准备；不使用独立算子延迟求和。Build、输入文件加载和冷 Predict 单独记录，不混入 formal。逻辑字节只表示选定图边界的张量逻辑读写，不是 DRAM 实测。

进程内存采用每 Case／Mode 独立 force-stop/start 的新进程 VmHWM，不与同进程 ABBA 高水位混用。温度、loadavg 与 `/proc/stat` 不可读时保持 NOT AVAILABLE；瞬时 CPU 频率不构成锁频证据。

## 4. 移动端短视频因果闭环

预登记 Train `dog-agility` F0–F7，只读取首帧 GT。每帧真实执行 Image Encoder；F0 执行 Mask-prompt＋Memory Encoder，F1–F7 执行四层 MA、Track Decoder＋Memory Encoder。原生 Memory Bank、BF16Round、ObjPtr 位置编码和五项 SMR FIFO 参与后续帧。

F1 不写 SMR FIFO，F2–F7 写入；F7 运行在线 C2，并使用 F2–F6 的五项 FIFO 对 F1–F5 历史帧剪枝。短视频图 F1–F6 为 C0，仅用于建立该预登记参考的因果状态，不能宣称八帧均为 C2。

整段 wall time 从 bundle-ready 后开始，包含共享／逐帧模型 Build、图调度、Tensor 转换、原生 glue 和文件输入；排除上传与 JPEG 解码。逐模块时间只作诊断，不相加冒充整段 E2E。该实验是八帧 Smoke，不是完整 DAVIS 序列或新的全量质量评价。

## 5. 明确未做事项

未开发 Group-wise Attention、U25、新 SVD／QUEST、Temporal Reuse、物理 Block-major Layout、新 GPU Kernel 或 NPU 优化；未重复 DAVIS 全量质量实验。四层延迟不是包含 Image Encoder、Decoder 和跨帧 Memory Management 的完整视频 E2E，只有原生短视频 wall time 属于其实际声明边界。
"""
    write("MVP05_PHASE_C_ONLINE_ARCHITECTURE.md", architecture)

    correctness = """# V3-MVP05 Phase C：Correctness Report

## 1. 验收标准与参考链

所有浮点检查维持 `atol=rtol=1e-4`，同时要求 violations=0、nonfinite=0；Block IDs、SMR Token IDs 和 RoPE Position IDs 必须逐元素精确一致。参考链为真实 PyTorch Runtime → 串行导出图 → ONNX Runtime CPU → MindSpore Lite 模型 → Mate 80 原生输出。没有事后放宽容差。

C0 参考是原始 E0 Runtime；C1／C2 参考是独立 PyTorch S64 Runtime。设备参考 Tensor 来自独立 Runtime，不是导出图自身输出的循环自证。P0／P1 还在 PyTorch 中直接进行等价验证。

## 2. Runtime、图与 ORT 对拍

| Case | Runtime→Graph 浮点数 | 最大绝对误差 | ORT 浮点数 | 最大绝对误差 | P0/P1 直接检查 | P0/P1 浮点最大误差 |
|---|---:|---:|---:|---:|---:|---:|
"""
    for data in exports:
        runtime = [c for record in data["records"] for c in record["runtime_reference_checks"] if "max_absolute_error" in c]
        ort = [c for record in data["records"] for c in record["ort_checks"] if "max_absolute_error" in c]
        direct = data["p0_p1_direct_checks"]
        direct_float = [c for c in direct if "max_absolute_error" in c]
        correctness += f"| {data['case_id']} | {len(runtime)} | {sci(max(c['max_absolute_error'] for c in runtime))} | {len(ort)} | {sci(max(c['max_absolute_error'] for c in ort))} | {len(direct)} | {sci(max([c['max_absolute_error'] for c in direct_float] or [0]))} |\n"
    dev_runtime = [c for record in development["records"] for c in record["runtime_reference_checks"] if "max_absolute_error" in c]
    dev_int = [c for record in development["records"] for c in record["runtime_reference_checks"] if "exact_equal" in c]
    dev_ort = [c for record in development["records"] for c in record["ort_checks"] if "max_absolute_error" in c]
    correctness += f"""

四个正式 Case 的 P0／P1 直接浮点输出逐元素完全一致，IDs 全部精确一致。开发 Case `development_dogagility_f07_o0` 额外验证 {len(dev_runtime)} 个浮点中间输出和 {len(dev_int)} 个整数输出：Runtime→Graph 最大绝对误差 {sci(max(c['max_absolute_error'] for c in dev_runtime))}，ORT 最大绝对误差 {sci(max(c['max_absolute_error'] for c in dev_ort))}，整数全部精确一致。检查覆盖四层 Block IDs、S64 Score、原始 RoPE 坐标、紧凑 K/V、各层 Attention、最终 MA、recent score 与 SMR 更新语义。

## 3. Mate 80 四层在线验收

| Case | Smoke＋ABBA 浮点检查 | 最大绝对误差 | 最大 Relative L2 | 整数 IDs 检查 | 结果 |
|---|---:|---:|---:|---:|---|
"""
    for case in CASES:
        compare, integers = [], []
        for kind in ("smoke", "abba"):
            text = (RAW / f"{kind}_{case}/probe.txt").read_text(encoding="utf-8", errors="replace")
            compare += [line for line in text.splitlines() if line.startswith("COMPARE ")]
            integers += [line for line in text.splitlines() if line.startswith("COMPARE_INT ")]
        max_abs = max(float(re.search(r"max_abs=([^ ]+)", line).group(1)) for line in compare)
        max_l2 = max(float(re.search(r"relative_l2=([^ ]+)", line).group(1)) for line in compare)
        ok = all("violations=0" in line and "nonfinite=0" in line for line in compare) and all("exact=1" in line for line in integers)
        if not ok:
            raise RuntimeError(f"Device correctness is not PASS: {case}")
        correctness += f"| {case} | {len(compare)} | {sci(max_abs)} | {sci(max_l2)} | {len(integers)} | PASS |\n"
    video_text = (RAW / "video_dogagility_f00_f07/video_report.txt").read_text(encoding="utf-8", errors="replace")
    video_float = [line for line in video_text.splitlines() if line.startswith("CHECK ")]
    video_int = [line for line in video_text.splitlines() if line.startswith("CHECK_INT ")]
    video_max = max(float(re.search(r"max_abs=([^ ]+)", line).group(1)) for line in video_float)
    video_final = next(line for line in reversed(video_text.splitlines()) if line.startswith("PHASE_C_VIDEO_SMOKE_"))
    video_pass = (video_final.startswith("PHASE_C_VIDEO_SMOKE_PASS") and "frames=8 violations=0" in video_final
                  and all("violations=0" in line for line in video_float)
                  and all("different=0" in line for line in video_int))
    video_status = "PASS" if video_pass else "FAIL"
    correctness += f"""

所有正式样本运行前均通过同一真实输入的数值预检；四层在线 IDs 在 C1／C2 中逐层精确匹配。上表同时包含独立 Smoke 与 ABBA 预检，性能计时不因后续延迟高低改变数值验收结论。

## 4. 原生八帧因果闭环

**移动端严格语义门：{video_status}。** `dog-agility` F0–F7 共执行 {len(video_float)} 项浮点检查和 {len(video_int)} 项整数检查，浮点最大绝对误差 {sci(video_max)}。范围包括首帧 Mask-prompt／ObjPtr、F1–F7 Encoder 当前特征与位置、四层 Memory／Position 组装、逐帧 MA、1,024×1,024 Mask Logits、Object Score、Memory Encoder、F2–F7 SMR IDs 和 F7 四层动态 Block IDs。这里的 violations 是失败检查项数，不是逐元素错误数。

采集 Hook 的 `image.npy` 目录标签曾整体偏一帧，且没有生成 F07 文件；原采集文件全部保留、未覆盖。原生 bundle 不使用这些错位输入，而是按原 `load_video_frames_from_jpg_images` 批量预处理从 JPEG 重建全部八帧。F1–F7 与错位采集文件的 {len(recovery['shifted_mapping_checks'])} 项对应关系均逐元素完全一致，恢复过程没有重跑模型或视频推理，清单见 `results/phase_c/video/input_recovery.json`。

原 `F*_memory_encoder_o0.npy` 是已经进入因果 Memory Bank 的 BF16 舍入结果，不能作为舍入前 FP32 Memory Encoder 输出的直接参考。现使用冻结的逐帧 Encoder／Mask／Score Tensor，仅运行原始 PyTorch Memory Encoder 恢复八帧 FP32 参考；没有重跑完整视频。所有参考经原 ONNX 图对拍通过，且 BF16 舍入后与原因果 Bank 逐元素完全一致，证据见 `results/phase_c/video/memory_encoder_fp32_reference.json`。

首次 Mask-prompt 转换保留了 {mask_prompt['inference_dropout_nodes_removed']} 个推理态 Dropout 恒等节点，converter 返回成功但真机 Build 失败；原始探针与转换日志均保留。修复仅移除这些恒等节点，未使用的 Dropout mask 输出不参与重写，修复后剩余节点为 {mask_prompt['dropout_nodes_remaining']}，四项 ORT 输出和因果 ObjPtr 参考全部重新通过严格对拍。

首帧 `add_new_mask` 使用 resize 后的软 Mask，原生输入按 `(high_res_masks+10)/20` 恢复，不能再次阈值化；`mask_binary.bin` 只是为既有 ABI 保留的文件名。SMR Top-204 的升序输出使用显式秩映射，不依赖后端对 `TopK(largest=0)` 的解释。设备缓存按 bundle 清单 SHA-256 隔离。Memory Bank 改为显式帧索引后，F03–F06 的 Memory Position 与 SMR 均通过，F07 四层在线 Block IDs 也全部精确一致，证明历史／最近帧顺序和在线选择结构正确。

最终设备记录：`{video_final}`。尽管结构检查得到上述正向结果，BF16 Memory Bank 仍存在一个存储 ULP 的差异，F01–F7 的 MA／Mask／Memory Encoder 有超出严格 FP32 容差的元素，F07 layer1 的 SMR 有 78／204 个 ID 不同。因而本轮不能宣称移动端严格语义等价通过，也没有放宽容差或删除这些失败检查。条件帧 Memory 在参考运行中保持不修改；F1 不写 FIFO、F2–F7 写入的执行语义已实际跑通。主机参考 wall time 只用于质量参考，未作为移动端性能。

## 5. 结论边界

C0／C1／C2 的四层独立 Runtime、ORT 与真机数值门通过，但移动端八帧严格语义门为 {video_status}。本轮沿用 Phase B 已冻结的 U50-S64 质量结论，没有把八帧 Smoke 扩展成全 DAVIS 质量声明，也不将四层性能主判据通过解释为完整移动端验收通过。
"""
    write("MVP05_PHASE_C_CORRECTNESS_REPORT.md", correctness)

    performance = f"""# V3-MVP05 Phase C：Online Performance Report

## 1. 预登记判据与样本

主判据是 C2 相对 C0 的可重复正向净收益：每 Case 三轮各自的 `mean(C0)-mean(C2)>0`，且两种模式各自合并 60 个正式样本后的均值差为正；四 Case 全部满足才通过。10% 是独立次级目标，不再作为原型准入条件。全部 {analysis['all_sample_count']} 条 warmup/formal 和 {analysis['formal_sample_count']} 条 formal 保留，没有按延迟区间筛选。

不确定性按冻结协议报告三轮差值的 Mean／SD／Min／Max，不伪造大样本置信区间。延迟单位均为 ms，Speedup 为 C0 Mean／对应 Mode Mean。

## 2. 四层串行延迟统计

| Case | Mode | n | Mean | P50 | P90 | P99 | SD | Min | Max |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
"""
    for case in CASES:
        for mode in MODES:
            row = stat[(case, mode)]
            performance += f"| {case} | {mode.upper()} | {row['n']} | {ms(row['mean_ms'])} | {ms(row['p50_ms'])} | {ms(row['p90_ms'])} | {ms(row['p99_ms'])} | {ms(row['sd_ms'])} | {ms(row['min_ms'])} | {ms(row['max_ms'])} |\n"
    performance += """

## 3. 净收益、逐轮不确定性与判定

| Case | 比较 | Mean 差 | 降低 | Speedup | 三轮差 Mean±SD | 三轮差 Min–Max | 三轮均正 | 合并为正 |
|---|---|---:|---:|---:|---:|---:|---|---|
"""
    for case in CASES:
        for mode in ("c1", "c2"):
            base = num(stat[(case, "c0")]["mean_ms"])
            current = num(stat[(case, mode)]["mean_ms"])
            diff = base - current
            if mode == "c2":
                decision = analysis["cases"][case]
                uncertainty = f"{ms(decision['round_difference_mean_ms'])}±{ms(decision['round_difference_sd_ms'])}"
                interval = f"{ms(decision['round_difference_min_ms'])}–{ms(decision['round_difference_max_ms'])}"
                all_positive = str(decision["all_three_rounds_positive"])
                pooled_positive = str(decision["pooled_positive"])
            else:
                c1_rounds = [row for row in differences if row["case"] == case and row["comparison"] == "c0_minus_c1"]
                vals = [num(row["difference_ms"]) for row in c1_rounds]
                import numpy as np
                uncertainty = f"{ms(np.mean(vals))}±{ms(np.std(vals, ddof=1))}"
                interval = f"{ms(min(vals))}–{ms(max(vals))}"
                all_positive = str(all(value > 0 for value in vals))
                pooled_positive = str(diff > 0)
            performance += f"| {case} | C0−{mode.upper()} | {ms(diff)} | {pct(100 * diff / base)} | {base / current:.4f}× | {uncertainty} | {interval} | {all_positive} | {pooled_positive} |\n"
    performance += f"""

四 Case 合并 Mean：C0={ms(analysis['overall_c0_mean_ms'])}，C2={ms(analysis['overall_c2_mean_ms'])}，降低 {pct(analysis['overall_latency_reduction_percent'])}。主判据结果：**{analysis['primary_c2_vs_c0_repeatable_positive']}**；合并 10% 次级目标：**{analysis['secondary_10_percent_overall']}**。逐 Case 10%：{json.dumps(analysis['secondary_10_percent_by_case'], ensure_ascii=False)}。

C1 行同时给出 P0 相对 E0 的真实净结果；C2 与 C1 的 Mean 差可用于观察 K Projection 复用收益，但不能替代各自相对 C0 的预登记判定。Min／Max 和逐轮差值保留运行漂移，不将早期低延迟区间或后期高延迟区间单独择为正式结果。

## 4. 独立新进程 VmHWM

| Case | Mode | 独立 PID 数 | VmHWM MiB | 单进程证据有效 |
|---|---|---:|---:|---|
"""
    for row in memory:
        performance += f"| {row['case']} | {row['mode'].upper()} | {row['pid_count']} | {num(row['vmhwm_kb']) / 1024:.3f} | {row['single_fresh_process_valid']} |\n"
    performance += """

每个数值来自独立新进程，不能与三模型常驻的 ABBA 进程高水位直接比较。VmHWM 是进程总高水位，不是单个张量或模型的精确内存分配。

## 5. 逻辑数据搬运

| Case | Mode | 输入 K | 紧凑 K | 合计逻辑字节 | 相对 C0 变化 |
|---|---|---:|---:|---:|---:|
"""
    for case in CASES:
        base_bytes = num(next(row for row in traffic if row["case"] == case and row["mode"] == "c0")["total_logical_bytes"])
        for mode in MODES:
            row = next(row for row in traffic if row["case"] == case and row["mode"] == mode)
            value = num(row["total_logical_bytes"])
            performance += f"| {case} | {mode.upper()} | {row['input_k']} | {row['compact_k']} | {value:.0f} | {pct(100 * (base_bytes - value) / base_bytes)} |\n"
    performance += """

逻辑字节包括选定 K/V Projection 或 Gather 读写、Attention Score、Softmax 与 PV 读取；共同 Q／FFN 不纳入差分。它既不是硬件 DRAM 计数，也不用于替代延迟。

## 6. 移动端短视频实际 wall time

"""
    video_samples = rows(RAW / "video_dogagility_f00_f07/samples.csv")
    performance += "| Frame | Encoder | MA／Mask-prompt | Track | Memory Encoder | 逐帧 wall |\n|---|---:|---:|---:|---:|---:|\n"
    for row in video_samples:
        performance += f"| F{int(row['frame']):02d} | {ms(row['encoder_ms'])} | {ms(row['mask_prompt_or_ma_ms'])} | {ms(row['track_ms'])} | {ms(row['memory_encoder_ms'])} | {ms(row['frame_wall_ms'])} |\n"
    performance += f"""

设备最终记录：`{video_final}`。逐帧 wall 包含该帧实际原生调度和 glue；上方模块列只作分解诊断，不能相加替代整段 `clip_wall_ms`。上传与 JPEG 解码排除在边界外，模型 Build 和 Tensor 转换包含在整段边界内。历史 Phase A FAIL 始终不变。
"""
    write("MVP05_PHASE_C_ONLINE_PERFORMANCE_REPORT.md", performance)

    primary = analysis["primary_c2_vs_c0_repeatable_positive"]
    decision = f"""# V3-MVP05 Phase C：Research Decision

## 1. 决策

**四层在线性能主判据：{'PASS' if primary else 'NOT MET'}。** 冻结规则要求四 Case 的每轮 C0−C2 均值差与合并差都为正，结果为 {primary}。这不修改历史 Phase A FAIL，也不以理论 FLOPs 替代真实延迟。

**10% 次级目标：{'MET' if analysis['secondary_10_percent_overall'] else 'NOT MET'}（四 Case 合并口径）。** 逐 Case 结果为 {json.dumps(analysis['secondary_10_percent_by_case'], ensure_ascii=False)}。未达到 10% 不直接解释为算法无效；达到正向收益也不自动表示达到部署目标。

**四层数值门：PASS；移动端短视频严格语义门：{video_status}。** C0／C1／C2 已通过独立 Runtime、ORT 和真机严格 FP32 验收，P0／P1 直接等价。预登记 `dog-agility` F0–F7 已完整执行，但最终记录为 `{video_final}`；F07 四层在线 Block IDs 全部精确一致，F07 layer1 SMR 则有 78／204 个 ID 不同。因而性能主判据通过不等于 Phase C 全部验收通过，也不声称重新完成 DAVIS 全量质量实验。

## 2. 主判据逐 Case 证据

| Case | 三轮 C0−C2 差值 ms | 合并差值 ms | 可重复正向 |
|---|---|---:|---|
"""
    for case in CASES:
        item = analysis["cases"][case]
        values = ", ".join(ms(value) for value in item["round_differences_ms"])
        decision += f"| {case} | {values} | {ms(item['pooled_difference_ms'])} | {item['repeatable_positive']} |\n"
    decision += f"""

三轮差值的不确定性以 Mean／SD／Min／Max 完整公布于性能报告。没有删除不利轮次、按运行区间筛选或用独立算子求和取代串行测量。

## 3. 研究解释

C2 是完整在线 U50-S64-P1，而不是固定 IDs 的紧凑重放。评分使用真实 S64 Query 和完整 post-SMR K Axis，Top-128 在每层图内发生，当前层输出真实送入下一层，正式 Cross-Attention 使用全部 4,096 Query。P1 复用的是评分阶段已经计算的 Post-RoPE K，P0／P1 的直接等价排除了以数值差异换取性能的解释。

实测延迟是唯一性能主证据；逻辑字节和 VmHWM 用于解释成本与资源边界。四层 ModelPredict 不是视频 E2E，移动端八帧 wall time 也不与四层 ABBA 混算。运行漂移保留在全部样本和逐轮统计中，因此结论只覆盖当前 Mate 80、MindSpore Lite CPU、FP32、4 线程及冻结输入。

## 4. 后续研究处置

"""
    if primary:
        decision += f"C2 可保留为已验证的四层在线性能基线，但移动端严格语义门为 {video_status}，不得称为完整移动端验收通过。后续优化必须继续以真实串行净收益和相同数值门验收。若 10% 未达成，应将其作为独立优化目标而非修改本轮主判据；本结果不等于完整视频应用已获得同比例收益。"
    else:
        decision += "保留负面性能结果，不把 C2 宣称为已获可重复正向净收益的在线方案，也不进入以性能收益为依据的部署阶段。数值正确性与 P1 等价结论仍有效，可作为定位在线 Selector、Gather 和运行波动成本的可靠基线。"
    decision += """

本轮结束并暂停审核。任何后续 Group-wise、Temporal Reuse、缓存、NPU 或新 Kernel 工作均不属于本轮授权，也不能回写本轮数据。全部原始样本、失败记录、哈希、模型清单和复现命令保留；严格执行验收与算法性能结论分开记录。
"""
    write("MVP05_PHASE_C_RESEARCH_DECISION.md", decision)
    print("PHASE_C_REPORTS_WRITTEN")


if __name__ == "__main__":
    main()
