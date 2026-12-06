"""Append the final Phase C.2 multi-sequence summary from preserved result tables."""
from __future__ import annotations

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "results/phase_c2"
SEQUENCES = ("dog-agility", "blackswan", "cows")
MARKER = "### 11.6 最终结果汇总"


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path: Path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main():
    analyses = {name: load_json(OUT / name / "analysis.json") for name in SEQUENCES}
    strict = {name: load_json(OUT / name / "strict_validation.json") for name in SEQUENCES}
    pair_rows = {name: rows(OUT / name / "pair_summary.csv") for name in SEQUENCES}
    pair_frames = {name: rows(OUT / name / "pair_frame_metrics.csv") for name in SEQUENCES}
    assert all(analyses[name]["status"] == "PASS" for name in SEQUENCES)
    assert all(strict[name]["status"] == "PASS" for name in SEQUENCES)
    assert all(not decision["sustained_runs"] for analysis in analyses.values()
               for decision in analysis["pair_decisions"].values())

    lines = [MARKER, "", "以下数值由 `analysis.json`、`pair_summary.csv`、`pair_frame_metrics.csv` 和 `strict_validation.json` 直接生成。三个序列均为 Train F0–F17 短片段，不是 DAVIS 官方全量评价。", "",
             "| Sequence | 总体 | 质量 | 结构 | 严格证据 | 文件数 | 最差报告帧 | 持续退化 |",
             "|---|---|---|---|---|---:|---|---|"]
    for name in SEQUENCES:
        analysis = analyses[name]
        lines.append(f"| {name} | {analysis['status']} | {analysis['quality_status']} | {analysis['structural_status']} | "
                     f"{strict[name]['evidence_status']} | {strict[name]['file_count']} | "
                     f"F{analysis['worst_report_frame']:02d}（{analysis['worst_report_pair']}） | 无 |")

    lines.extend(["", "四个有方向配对均定义为第二路径减第一路径；`full` 为 F1–F17，`post-F7` 为 F7–F17。", "",
                  "| Sequence | Pair | Full ΔJ | Full ΔJ&F | Post-F7 ΔJ | Post-F7 ΔJ&F |",
                  "|---|---|---:|---:|---:|---:|"])
    for name in SEQUENCES:
        for row in pair_rows[name]:
            lines.append(f"| {name} | {row['pair']} | {float(row['full_delta_J']):+.9f} | "
                         f"{float(row['full_delta_J&F']):+.9f} | {float(row['post_f7_delta_J']):+.9f} | "
                         f"{float(row['post_f7_delta_J&F']):+.9f} |")

    lines.extend(["", "冻结规则选出的最差报告样本为：", ""])
    for name in SEQUENCES:
        analysis = analyses[name]
        pair = analysis["worst_report_pair"]
        frame = analysis["worst_report_frame"]
        row = next(item for item in pair_frames[name]
                   if item["pair"] == pair and int(item["frame"]) == frame)
        lines.append(f"- {name} F{frame:02d}（{pair}）：ΔJ={float(row['delta_J']):+.9f}，"
                     f"ΔF={float(row['delta_F']):+.9f}，ΔJ&F={float(row['delta_J&F']):+.9f}。")

    lines.extend(["", "所有 M2 均只在 F7–F17 持续在线 C2，首帧 GT 之外没有参考注入、参考写回、冻结 Block IDs 或后续 Memory。"
                  "Logits、BF16 Bank、FP32 Memory、SMR／Block IDs、Top-K 边界和 FIFO 数值差异均保留为诊断，未以 M0/M2 接近替代部署正确性判断。", "",
                  "入口恢复时，重复 apply 造成 video adapter 的共享文件状态与旧备份不匹配，首次 `--restore` 报 `backup identity mismatch cmake`。"
                  "未强行覆盖共享文件；仅删除两个 video 专有入口后，使用已逐项核验的 B1 备份恢复 cmake／module／pages，三个 SHA-256 分别为 "
                  "`150ebce1fec30000bcb08818a2b6555dc613875e86aeef315c890577d2733829`、"
                  "`3986a3f098d686b3a8d60f7daf52f71fa9cabee865a4f92959b25aaea38c6bb3`、"
                  "`c5ac481693c80217eb7a052c8b5a7f68c6d0167e2d0f5e24afc307a314531920`。"
                  "Phase C／B1 页面和 Ability 均不存在，CPU 入口保留。详见 `results/phase_c2/entry_restore_incident.json`；该处理不重跑、不修改科学结果。", "",
                  "主片段及两个预登记泛化片段均独立通过质量、结构和严格证据验收。按冻结停止规则，完成后暂停审核，不自动扩展到全量 Val。"
                  "Phase A FAIL、Phase C 严格 FAIL、Phase C.1 原生数值 FAIL，以及 Phase C 四层在线性能主判据 PASS／合并降低 11.594% 均保持不变。", ""])

    reproduction = ROOT / "REPRODUCTION.md"
    text = reproduction.read_text(encoding="utf-8")
    if MARKER in text:
        text = text.split(MARKER, 1)[0].rstrip() + "\n\n"
    else:
        text = text.rstrip() + "\n\n"
    reproduction.write_text(text + "\n".join(lines), encoding="utf-8")
    print("WROTE final Phase C.2 reproduction summary")


if __name__ == "__main__":
    main()
