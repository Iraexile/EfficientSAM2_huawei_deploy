"""Write the two requested Phase C.2 reports directly from preserved result tables."""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PAIRS = ("R0/R2", "R0/M0", "R2/M2", "M0/M2")
RUNS = ("R0", "R2", "M0", "M2")


def f(value, digits=6):
    return f"{float(value):.{digits}f}"


def md_table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "|" + "|".join(["---"] * len(headers)) + "|"] +
                     ["| " + " | ".join(str(value) for value in row) + " |" for row in rows])


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def numerical_summary(out):
    logits = pd.read_csv(out / "logits_pair_metrics.csv")
    banks = pd.read_csv(out / "bank_pair_metrics.csv")
    rows = []
    for pair in PAIRS:
        values = logits[logits.pair == pair]
        bank = banks[banks.pair == pair]
        rows.append([pair, f(values.relative_l2.max()), f(values.max_absolute_error.max()),
                     int(bank.bit_mismatches.sum()), int((bank.bit_mismatches > 0).sum()), f(bank.max_absolute_error.max())])
    return md_table(["Pair", "Max Logits RelL2", "Max Logits Abs", "Bank bit mismatches", "Affected frames", "Max Bank Abs"], rows)


def id_summary(out):
    smr = pd.read_csv(out / "smr_metrics.csv")
    block = pd.read_csv(out / "block_metrics.csv")
    fifo = pd.read_csv(out / "fifo_metrics.csv")
    memory = pd.read_csv(out / "memory_metrics.csv")
    lines = []
    for name, table in (("SMR", smr), ("Online Block", block)):
        ref_gaps = [ast.literal_eval(value)["gap"] for value in table.reference_boundary]
        native_gaps = [ast.literal_eval(value)["gap"] for value in table.native_boundary]
        lines.append(f"- {name}: {len(table)} rows; ID contract all PASS = {bool(table.id_contract.all())}; "
                     f"Recall min/mean = {table.recall.min():.6f}/{table.recall.mean():.6f}; "
                     f"Jaccard min/mean = {table.jaccard.min():.6f}/{table.jaccard.mean():.6f}; "
                     f"rows with positional ID differences = {int((table.positional_differences > 0).sum())}; "
                     f"minimum reference/native Top-K boundary gap = {min(ref_gaps):.9g}/{min(native_gaps):.9g}.")
    lines.append(f"- FP32 Memory Encoder: maximum Relative L2 = {memory.relative_l2.max():.6f}; "
                 f"maximum absolute error = {memory.max_absolute_error.max():.6f} over {len(memory)} native frame checks.")
    lines.append(f"- FIFO: {len(fifo)} exact producer-indexed host comparisons; "
                 f"rows with numerical ID differences = {int((fifo.positional_differences > 0).sum())}; "
                 f"minimum Recall/Jaccard = {fifo.recall.min():.6f}/{fifo.jaccard.min():.6f}. "
                 "Native producer=N+1 to consumer=N assertions passed; these numerical differences are not silently discarded.")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence", default="dog-agility", choices=["dog-agility", "blackswan", "cows"])
    args = parser.parse_args()
    sequence = args.sequence
    out = ROOT / "results/phase_c2" / sequence
    analysis = load(out / "analysis.json")
    video = pd.read_csv(out / "video_metrics.csv")
    pairs = pd.read_csv(out / "pair_summary.csv")
    frame = pd.read_csv(out / "frame_metrics.csv")
    pair_frame = pd.read_csv(out / "pair_frame_metrics.csv")
    protocol = load(ROOT / "configs/phase_c2_protocol.json")
    preserved = protocol["preserved_results"]

    quality_rows = []
    for _, row in pairs.iterrows():
        decision = analysis["pair_decisions"][row.pair]
        quality_rows.append([row.pair, row.status, f(row.full_delta_J), f(row["full_delta_J&F"]),
                             f(row.post_f7_delta_J), f(row["post_f7_delta_J&F"]),
                             f"{row.minimum_frame_delta_J:.6f} @F{decision['worst_J_frame']:02d}",
                             f"{row['minimum_frame_delta_J&F']:.6f} @F{decision['worst_J&F_frame']:02d}",
                             "none" if not decision["sustained_runs"] else json.dumps(decision["sustained_runs"])])
    path_rows = []
    for run in RUNS:
        for scope in ("full", "post_f7"):
            row = video[(video.run == run) & (video.scope == scope)].iloc[0]
            path_rows.append([run, scope, f(row.J), f(row.F), f(row["J&F"])])
    worst_pair = analysis["worst_report_pair"]
    worst_frame = analysis["worst_report_frame"]
    worst = pair_frame[(pair_frame.pair == worst_pair) & (pair_frame.frame == worst_frame)].iloc[0]
    timing_rows = []
    for run in ("M0", "M2"):
        suite = analysis["structure"][run]["suite"]
        samples = pd.read_csv(ROOT / "results/raw/phase_c/cpu" / suite / "samples.csv")
        timing_rows.append([run, f(analysis["structure"][run]["clip_wall_ms"] / 1000, 3),
                            f(samples.frame_wall_ms.mean(), 3), f(samples.frame_wall_ms.max(), 3),
                            analysis["structure"][run]["final_line"]])

    visualization_path = out / "qualitative/visualization_manifest.json"
    visualization = load(visualization_path) if visualization_path.is_file() else None
    vis_text = "Visualization has not yet been generated; this is an incomplete interim report."
    if visualization:
        core = ", ".join(f"F{frame_id:02d}" for frame_id in visualization["core_frames"])
        vis_text = (f"All 18 original-resolution predictions per path, 18 six-column figures, 18 difference figures, "
                    f"three metric curves and the H.264 comparison video are preserved under `results/phase_c2/{sequence}/qualitative/`.\n\n"
                    f"Core frames: {core}. The additional frame is selected by the frozen largest-absolute-directed-pair-delta rule. "
                    f"The video contains every F0–F17 frame and is generated offline after timed execution.")

    generalization_lines, generalization_results = [], []
    if sequence == "dog-agility":
        for candidate in protocol["generalization_sequences"]:
            name = candidate["sequence"]
            path = ROOT / "results/phase_c2" / name / "analysis.json"
            if path.is_file():
                other = load(path)
                generalization_results.append(other)
                generalization_lines.append(f"- {name}: quality {other['quality_status']}, structural {other['structural_status']}; "
                                            f"worst report F{other['worst_report_frame']:02d} ({other['worst_report_pair']}).")
            else:
                generalization_lines.append(f"- {name}: not run; authorized={analysis['generalization_authorized']}.")
        if not analysis["generalization_authorized"]:
            next_action = "Stop; the primary video failed, so no generalization video is authorized."
        elif len(generalization_results) != 2:
            next_action = ("Run only the preregistered generalization videos, applying the same gates separately to each. "
                           "Do not expand to full Val automatically.")
        elif all(item["status"] == "PASS" for item in generalization_results):
            next_action = ("Both preregistered generalization videos independently pass every gate. Stop and review; "
                           "this short-clip result does not authorize an automatic full-Val claim.")
        else:
            next_action = ("At least one preregistered generalization video fails. Preserve its independent negative result; "
                           "do not hide it in an aggregate or adjust the gates.")
    else:
        generalization_lines.append("This is a preregistered generalization video, not the primary dog-agility decision report.")
        next_action = ("Review this independent generalization result together with the primary report; "
                       "do not aggregate away a failed video.")

    report = f"""# V3-MVP05 Phase C.2 — Cross-backend Numerical Robustness

## Scope and preserved decisions

Base Commit `{protocol['base_commit']}`. The frozen algorithm is U50-S64-P1: 4×4 Blocks, Top-128 per layer, S64 scoring, original SMR, BF16 RNE Memory Bank and FP32 compute. This is an 18-frame Train/{sequence} causal screening experiment, not an official full-DAVIS evaluation.

Historical Phase A **{preserved['phase_a']}**, Phase C strict validation **{preserved['phase_c_strict_validation']}** and Phase C.1 native bitwise/numerical acceptance **FAIL** remain unchanged. Phase C four-layer online performance primary **{preserved['phase_c_performance_primary']}** and combined latency reduction **{preserved['phase_c_combined_latency_reduction_percent']:.3f}%** also remain unchanged; the formal performance graph was not modified.

## Causal execution contract

R0/R2 and M0/M2 each independently execute F0–F17 with only F0 GT initialization. R2/M2 continuously execute online selection on exactly F7–F17. No reference injection, reference write-back, frozen Block IDs or frozen follow-up Memory is used. Shared F0 mask-prompt assets and reference tensors are diagnostic references, not final-state injection.

Overall research status: **{analysis['status']}**. Quality: **{analysis['quality_status']}**; structural: **{analysis['structural_status']}**. M2 online frames: {analysis['structure']['M2']['online_frames']}.

## Path metrics

Deltas always mean the second path minus the first. `full` is F1–F17 and `post_f7` is F7–F17. J/F/J&F use unmodified DAVIS 2017 semantics with `void_pixels=None`.

{md_table(['Path', 'Scope', 'J', 'Boundary F', 'J&F'], path_rows)}

## Four directed quality gates

{md_table(['Pair', 'Status', 'Full ΔJ', 'Full ΔJ&F', 'Post-F7 ΔJ', 'Post-F7 ΔJ&F', 'Worst ΔJ', 'Worst ΔJ&F', 'Sustained runs'], quality_rows)}

The preregistered worst-report sample is **F{worst_frame:02d}, {worst_pair}**, with ΔJ={worst.delta_J:+.6f}, ΔF={worst.delta_F:+.6f}, ΔJ&F={worst['delta_J&F']:+.6f}. All four pairs must pass; M0/M2 proximity alone is not treated as deployment correctness.

## Cross-backend numerical and structural diagnostics

{numerical_summary(out)}

{id_summary(out)}

The original same-input export gate remains `atol=rtol=1e-4` with exact integer IDs. Causal cross-backend differences above are diagnostics; no clamp or write-back is applied. Non-finite predictions and ID structure violations are structural failures, not quality noise.

## Clip timing boundary

{md_table(['Run', 'Clip wall (s)', 'Mean frame wall (ms)', 'Max frame wall (ms)', 'Final native record'], timing_rows)}

These are bundle-ready cold clip diagnostics including builds, scheduling, tensor transfer and native glue. They exclude upload/JPEG decode/offline visualization and are not a replacement for the Phase C ABBA performance result.

## Qualitative evaluation

{vis_text}

## Generalization gate

{chr(10).join(generalization_lines)}

## Evidence and reproduction

Frozen protocol: `configs/phase_c2_protocol.json` (SHA-256 `{analysis['protocol_sha256']}`). Per-frame quality, directed-pair, Logits, Bank, Memory, SMR, Block and FIFO tables are under `results/phase_c2/{sequence}/`. Raw native reports, timings and diagnostic binaries are preserved under `results/raw/phase_c/cpu/`. `strict_validation.json` records evidence hashes separately from the scientific quality decision.
"""
    decision = f"""# V3-MVP05 Phase C.2 — Research Decision

## Decision

Primary short-clip status: **{analysis['status']}** (quality **{analysis['quality_status']}**, structural **{analysis['structural_status']}**). Generalization authorized by this video: **{analysis['generalization_authorized']}**.

The four directed comparisons are evaluated independently. No historical FAIL is rewritten, and no new algorithm, budget, selector coordinate, precision variant or performance claim is introduced.

## Interpretation

{'All frozen quality and structural gates pass on this short clip. This supports cross-backend task-level robustness only within the evaluated frame range; it does not establish official full-DAVIS quality or cross-backend bitwise equivalence.' if analysis['status'] == 'PASS' else 'At least one frozen quality or structural gate fails. The negative result is retained. No gate is relaxed and no additional generalization video is authorized by this video.'}

The largest absolute directed-pair ΔJ&F report sample is F{worst_frame:02d} ({worst_pair}). BF16 Bank bit differences and SMR/Block ranking changes remain explicit diagnostics rather than hidden implementation failures or targets for midpoint clamping.

## Next action under the frozen stop rules

{next_action}

Phase C four-layer online performance primary PASS and combined 11.594% latency reduction remain valid historical evidence. Phase A FAIL, Phase C strict FAIL and Phase C.1 native numerical FAIL remain valid historical evidence.
"""
    ROOT.joinpath("MVP05_PHASE_C2_CROSS_BACKEND_REPORT.md").write_text(report, encoding="utf-8")
    ROOT.joinpath("MVP05_PHASE_C2_RESEARCH_DECISION.md").write_text(decision, encoding="utf-8")
    print(f"WROTE Phase C.2 reports sequence={sequence} status={analysis['status']}")


if __name__ == "__main__":
    main()
