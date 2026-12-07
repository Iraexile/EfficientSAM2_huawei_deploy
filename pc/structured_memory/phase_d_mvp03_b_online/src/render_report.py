"""Render the public report exclusively from frozen precheck and ABBA outputs."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PRECHECK = ROOT / "results/precheck"
PROFILE = ROOT / "results/profile"

LABELS = {
    "build_memory_online_sum_ms": "四层 BuildMemory，F7–F17 合计",
    "ma_module_online_sum_ms": "MA 完整模块，F7–F17 合计",
    "model_predict_online_sum_ms": "纯 ModelPredict，F7–F17 合计",
    "online_frames_wall_ms": "稳态帧 E2E，F7–F17 合计",
    "frames_wall_ms": "F0–F17 全帧累计",
    "clip_wall_ms": "完整片段（含初始化）",
    "initialization_ms": "初始化／共享模型构建",
}
DECISIONS = {
    "STABLE_POSITIVE_NET_GAIN": "稳定正向净收益",
    "POSITIVE_MEAN_NOT_IDENTIFIABLE": "均值为正，但净收益不可辨识",
    "MEAN_REGRESSION": "均值退化",
    "NO_MEAN_CHANGE": "均值无变化",
}


def fmt(value):
    return f"{float(value):.3f}"


def main():
    gate_path = PRECHECK / "PERFORMANCE_GATE_PASS.json"
    if not gate_path.is_file():
        raise RuntimeError("Precheck has not passed; performance report is forbidden")
    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    summary = json.loads((PROFILE / "summary.json").read_text(encoding="utf-8"))
    with (PROFILE / "round_paired_metrics.csv").open(newline="", encoding="utf-8") as handle:
        paired = list(csv.DictReader(handle))
    rows_by_metric = {metric: [row for row in paired if row["metric"] == metric] for metric in LABELS}
    assert all(len(rows) == 3 for rows in rows_by_metric.values())

    lines = [
        "# Phase D MVP-03-B / MVP-04：B2 四层完整在线真机性能报告",
        "",
        "## 结论",
        "",
        "本实验仅评价 Direct SMR IDs（B2）相对冻结 U50-S64-P1（B0）的同输入真实在线收益，不改变模型、图、权重、SMR、Attention、Bank 数值或选择算法。所有运行均保留，未按结果筛样或追加轮次。",
        "",
    ]
    online = summary["paired_summary"]["online_frames_wall_ms"]
    if online["stable_positive_net_gain"]:
        lines.append("**主要判据：B2 在 F7–F17 帧级 E2E 上获得预登记定义下的稳定正向净收益。**")
    else:
        lines.append("**主要判据：B2 未获得预登记定义下的稳定正向帧级 E2E 净收益，暂停 B2，不开展额外优化变体或反复重测。**")
    lines += [
        "",
        "局部 BuildMemory 的收益不自动代表完整在线净收益；纯 ModelPredict 不包含 B2 所修改的 Memory 构建路径，其变化主要反映运行波动。",
        "",
        "## 固定实验身份",
        "",
        "- 冻结基线：`f90cda717d4eafdda9bf111e836a4f9cdbd51a59`。",
        "- Codex 离线验收：`c19fafc46291ee8488424f834c1ae8489809a918`。",
        "- 候选及局部补证：`ca614fdaa2c9021226a4035b523be492f36e93e3`。",
        "- Mate 80、MindSpore Lite CPU、FP32、4 线程、ARM64；实际 native 配置为 `-O0`。",
        "- dog-agility F0–F17，首帧初始化，F7 起在线；主要稳态区间 F7–F17。",
        f"- 固定输入 Manifest SHA-256：`{summary['source_manifest_sha256']}`。",
        "- 每轮 `B0(a1) → B2(b1) → B2(b2) → B0(a2)`，共 3 轮、12 次独立完整视频运行。",
        "",
        "## 最小正确性预检",
        "",
        f"B0/B2 各完成一次完整 18 帧因果推理，共严格逐字节比较 **{gate['comparison_count']} 项**，失败 **{gate['comparison_failures']} 项**。F8–F17 滑窗关键子集 **{gate['f8_f17_sliding_comparisons']} 项**全部一致：{str(gate['f8_f17_all_byte_equal']).lower()}。Memory／Position、Mask Logits、Bank、Pointer、SMR IDs／Mass、Block IDs／Scores、Memory Encoder 和 Object Score 均纳入比较。",
        "",
        f"历史参考诊断失败计数原样保留：B0={gate['run_metadata']['B0']['diagnostic_failures_preserved']}，B2={gate['run_metadata']['B2']['diagnostic_failures_preserved']}；这些历史参考差异没有被当作 B0/B2 同输入等价性门。两次运行均无参考注入，整数 ID、Pointer 和 F8–F17 FIFO 契约通过。",
        "",
        "B2 在原生 18 帧成功结束后发生一次 HTTP peer receive 中断，本地部分上传停在 222 个文件。未重跑因果推理：保留部分上传证据后，以 HDC 从同一设备缓存回收 463 个预期文件并完成大小／完成标记检查，再执行上述 460 项比较。该传输事件不计入性能，详见 `results/precheck/transport_recovery.json`。",
        "",
        "## 逐帧分布（F7–F17）",
        "",
        "每变体 6 次运行 × 11 帧 = 66 个帧样本；单位均为 ms。P90 使用线性插值。",
        "",
        "| 指标 | B0 Mean | B0 P50 | B0 P90 | B2 Mean | B2 P50 | B2 P90 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for metric, label in (
        ("build_memory_ms", "四层 BuildMemory／帧"),
        ("ma_module_ms", "MA 完整模块／帧"),
        ("model_predict_ms", "纯 ModelPredict／帧"),
        ("frame_wall_ms", "帧级 E2E／帧"),
    ):
        b0 = summary["frame_distributions"][f"B0.{metric}.F7_F17_frames"]
        b2 = summary["frame_distributions"][f"B2.{metric}.F7_F17_frames"]
        lines.append(f"| {label} | {fmt(b0['mean_ms'])} | {fmt(b0['p50_ms'])} | {fmt(b0['p90_ms'])} | {fmt(b2['mean_ms'])} | {fmt(b2['p50_ms'])} | {fmt(b2['p90_ms'])} |")

    lines += [
        "",
        "## 三轮 ABBA 配对结果",
        "",
        "每轮分别平均两个 B0 与两个 B2，再计算 `B0−B2`。下表 B0/B2 均值为三轮配对均值的平均；差值为三轮配对差均值。",
        "",
        "| 运行级指标 | B0 ms | B2 ms | 三轮差 B0−B2 ms | 平均差 ms | 95% CI ms | 平均降低 | Speedup | 判定 |",
        "|---|---:|---:|---|---:|---|---:|---:|---|",
    ]
    for metric, label in LABELS.items():
        rows = rows_by_metric[metric]
        pair = summary["paired_summary"][metric]
        b0 = statistics.fmean(float(row["b0_mean_ms"]) for row in rows)
        b2 = statistics.fmean(float(row["b2_mean_ms"]) for row in rows)
        deltas = ", ".join(fmt(value) for value in pair["paired_deltas_b0_minus_b2_ms"])
        low, high = pair["paired_t_95_ci_ms"]
        reduction = 100 * (b0 - b2) / b0
        speedup = b0 / b2
        lines.append(
            f"| {label} | {fmt(b0)} | {fmt(b2)} | {deltas} | {fmt(pair['mean_delta_ms'])} "
            f"| [{fmt(low)}, {fmt(high)}] | {reduction:.3f}% | {speedup:.5f}× | {DECISIONS[pair['decision']]} |"
        )

    lines += [
        "",
        "## 分别回答研究问题",
        "",
    ]
    for metric, question in (
        ("build_memory_online_sum_ms", "完整 Memory 构建是否加速"),
        ("online_frames_wall_ms", "在线净收益是否可辨识"),
        ("clip_wall_ms", "完整片段推理是否退化"),
    ):
        pair = summary["paired_summary"][metric]
        lines.append(f"- **{question}：**{DECISIONS[pair['decision']]}；三轮差为 {', '.join(fmt(value) for value in pair['paired_deltas_b0_minus_b2_ms'])} ms，95% CI 为 [{fmt(pair['paired_t_95_ci_ms'][0])}, {fmt(pair['paired_t_95_ci_ms'][1])}] ms。")

    lines += [
        "",
        "## 测量边界与环境",
        "",
        "- `BuildMemory` 包含四层真实调用及 B2 全部重复 ID 校验；B2 的零复制仅限 SMR ID 索引，不免除其他 Memory／Position／Pointer 工作。",
        "- `MA 完整模块` 包含 Token 化、Memory 构建、逐帧图 Build、FeedInputs、Predict、输出与 ID 提取、FIFO 更新及布局转换，不含 Track Decoder。",
        "- `ModelPredict` 只是各模型 Predict 之和，不包含输入加载、图 Build、Memory 构建和 glue，不能冒充 E2E。",
        "- `帧级 E2E` 是 native 单帧 wall time；完整片段另含共享初始化。输入下载、结果上传、离线统计及大 Tensor 诊断 I/O 不计入正式计时。",
        "- 正式阶段最初两次启动均在进入 native 前因设备无法连接本机服务而失败，正式样本为 0；重建 HDC 反向端口转发后按原顺序恢复。后续作业复用同一共享输入缓存，HAP／SO、算法、计时路径和队列顺序均未改变，未删除或筛选样本，详见 `results/profile/startup_recovery.json`。",
        "- 起止温度、8 CPU 频率、loadavg、VmRSS／VmHWM／线程数见 `results/profile/environment_summary.csv`；不可读取的权限项保留为空，不作推测。",
        "",
        "## 不确定性与限制",
        "",
        "- 只有 3 个配对轮次；t 区间仅用于描述小样本不确定性，不证明广泛统计显著性。",
        "- 只覆盖 dog-agility 单片段、单设备、CPU FP32 4 线程及当前 `-O0` 构建，不外推到多视频、其他设备、NPU/GPU 或发布优化构建。",
        "- 正式运行关闭历史参考对拍，但保留相同结构／有限性／ID／FIFO／无注入检查；同输入数值等价性由前置完整预检保证。",
        "- 本成果为 ordinary artifact，不是正式 GACP Result／Approval／Claim，不推进任务状态，也不启动多视频或后续优化。",
        "",
        "## 证据索引",
        "",
        "- `PROTOCOL.md`：预登记协议和停止规则。",
        "- `BUILD_ENVIRONMENT.md`：实际编译参数与 HAP／SO 哈希。",
        "- `results/precheck/`：460 项逐字节比较与性能准入门。",
        "- `results/profile/raw/`：12 份原始逐帧 CSV。",
        "- `results/profile/all_frame_timings.csv`：全部 216 行合并样本。",
        "- `results/profile/round_paired_metrics.csv`、`summary.json`：配对结果与分布统计。",
        "- `REPRODUCTION.md`：构建、设备运行、预检、ABBA 和统计命令。",
        "",
    ]
    (ROOT / "MVP03_B_ONLINE_PERFORMANCE_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print("report_written=MVP03_B_ONLINE_PERFORMANCE_REPORT.md")


if __name__ == "__main__":
    main()
