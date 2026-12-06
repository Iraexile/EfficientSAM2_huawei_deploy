"""Generate frozen-protocol Phase C.2 qualitative figures and comparison video offline."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

import imageio_ffmpeg
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WORKSPACE = ROOT.parents[2]
RUNS = ("R0", "R2", "M0", "M2")
LABELS = {"R0": "PC E0", "R2": "PC V3", "M0": "Mate 80 E0", "M2": "Mate 80 V3"}
COLORS = {"R0": "#1f77b4", "R2": "#d62728", "M0": "#2ca02c", "M2": "#9467bd"}
PANEL_W, PANEL_H = 427, 240
CAPTION_H = 72
ALPHA = 0.45
CYAN = np.array([0, 255, 255], dtype=np.float32)
YELLOW = np.array([255, 215, 0], dtype=np.float32)
RED = np.array([255, 0, 0], dtype=np.float32)
BLUE = np.array([0, 80, 255], dtype=np.float32)
ORANGE = np.array([255, 140, 0], dtype=np.float32)
MAGENTA = np.array([255, 0, 255], dtype=np.float32)


def sha256(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def font(size: int, bold: bool = False):
    properties = font_manager.FontProperties(family="DejaVu Sans", weight="bold" if bold else "normal")
    return ImageFont.truetype(font_manager.findfont(properties), size)


def overlay(image: Image.Image, mask: np.ndarray, color: np.ndarray):
    base = np.asarray(image.convert("RGB"), dtype=np.float32)
    base[mask] = (1.0 - ALPHA) * base[mask] + ALPHA * color
    return Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))


def resized(image: Image.Image):
    return image.resize((PANEL_W, PANEL_H), Image.Resampling.LANCZOS)


def metric_text(metrics: pd.DataFrame, run: str, frame: int):
    row = metrics[(metrics.run == run) & (metrics.frame == frame)]
    if len(row) != 1:
        raise RuntimeError(f"Missing unique metric row {run} F{frame:02d}")
    row = row.iloc[0]
    return f"J={row.J:.4f}  F={row.F:.4f}  J&F={row['J&F']:.4f}"


def panel(image: Image.Image, title: str, caption: str = ""):
    canvas = Image.new("RGB", (PANEL_W, PANEL_H + CAPTION_H), "white")
    canvas.paste(resized(image), (0, 0))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, PANEL_H + 5), title, fill="black", font=font(16, True))
    if caption:
        draw.text((8, PANEL_H + 32), caption, fill="black", font=font(13))
    return canvas


def join_panels(panels, path: Path):
    canvas = Image.new("RGB", (sum(item.width for item in panels), panels[0].height), "white")
    x = 0
    for item in panels:
        canvas.paste(item, (x, 0))
        x += item.width
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, optimize=True)


def load_mask(root: Path, sequence: str, run: str, image_path: Path):
    path = root / sequence / run / sequence / image_path.with_suffix(".png").name
    with Image.open(path) as image:
        return np.asarray(image).copy() == 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence", default="dog-agility", choices=["dog-agility", "blackswan", "cows"])
    parser.add_argument("--fps", type=int, default=2)
    args = parser.parse_args()
    sequence = args.sequence
    out = ROOT / "results/phase_c2" / sequence
    qualitative = out / "qualitative"
    analysis_path = out / "analysis.json"
    metrics_path = out / "frame_metrics.csv"
    analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
    metrics = pd.read_csv(metrics_path)
    if len(metrics) != 72 or set(metrics.run) != set(RUNS):
        raise RuntimeError("Expected 18 frames for each of R0/R2/M0/M2")
    images = sorted((WORKSPACE / "pc/outputs/davis2017/DAVIS/JPEGImages/480p" / sequence).glob("*.jpg"),
                    key=lambda path: int(path.stem))[:18]
    annotations = sorted((WORKSPACE / "pc/outputs/davis2017/DAVIS/Annotations/480p" / sequence).glob("*.png"),
                         key=lambda path: int(path.stem))[:18]
    if len(images) != 18 or len(annotations) != 18:
        raise RuntimeError("Frozen source frames are incomplete")
    prediction_root = ROOT / "results/phase_c2/predictions"

    for frame, (image_path, gt_path) in enumerate(zip(images, annotations)):
        fn = f"F{frame:02d}"
        with Image.open(image_path) as source:
            original = source.convert("RGB")
        with Image.open(gt_path) as source:
            gt = np.asarray(source).copy() == 1
        masks = {run: load_mask(prediction_root, sequence, run, image_path) for run in RUNS}
        if any(mask.shape != gt.shape for mask in masks.values()):
            raise RuntimeError(f"Prediction geometry mismatch at {fn}")
        panels = [panel(original, f"{fn}  Original"),
                  panel(overlay(original, gt, YELLOW), f"{fn}  GT", "yellow: ground truth")]
        for run in RUNS:
            panels.append(panel(overlay(original, masks[run], CYAN), f"{fn}  {LABELS[run]}",
                                metric_text(metrics, run, frame)))
        join_panels(panels, qualitative / "six_column" / f"{fn}.png")

        difference_panels = []
        for run in RUNS:
            fp = masks[run] & ~gt
            fn_mask = ~masks[run] & gt
            difference = overlay(overlay(original, fn_mask, BLUE), fp, RED)
            counts = f"FP={int(fp.sum())}  FN={int(fn_mask.sum())}"
            difference_panels.append(panel(difference, f"{fn}  {LABELS[run]} FP/FN",
                                           metric_text(metrics, run, frame) + "\n" + counts))
        m0_only = masks["M0"] & ~masks["M2"]
        m2_only = masks["M2"] & ~masks["M0"]
        pair_difference = overlay(overlay(original, m2_only, MAGENTA), m0_only, ORANGE)
        pair_row = metrics[(metrics.run == "M0") & (metrics.frame == frame)].iloc[0]
        pair_row_m2 = metrics[(metrics.run == "M2") & (metrics.frame == frame)].iloc[0]
        delta = pair_row_m2["J&F"] - pair_row["J&F"]
        difference_panels.append(panel(pair_difference, f"{fn}  Mate E0 versus V3",
                                       f"M0-only={int(m0_only.sum())}  M2-only={int(m2_only.sum())}  delta J&F={delta:+.4f}"))
        join_panels(difference_panels, qualitative / "differences" / f"{fn}.png")

    curves = qualitative / "curves"
    curves.mkdir(parents=True, exist_ok=True)
    for metric, ylabel, filename in (("J", "GT IoU (J)", "j_curve.png"),
                                     ("F", "Boundary F", "boundary_f_curve.png"),
                                     ("J&F", "J&F", "jf_curve.png")):
        fig, ax = plt.subplots(figsize=(10.5, 5.4), dpi=160)
        for run in RUNS:
            selected = metrics[metrics.run == run].sort_values("frame")
            ax.plot(selected.frame, selected[metric], marker="o", markersize=3.5, linewidth=1.8,
                    color=COLORS[run], label=LABELS[run])
        ax.axvline(7, color="black", linestyle="--", linewidth=1.2, label="V3 online starts (F7)")
        ax.set_xlim(0, 17)
        ax.set_ylim(0, 1.02)
        ax.set_xticks(range(18))
        ax.set_xlabel("Frame")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{sequence}: four independent causal paths, F0-F17")
        ax.grid(alpha=0.25)
        ax.legend(ncol=3, fontsize=9, loc="lower left")
        fig.tight_layout()
        fig.savefig(curves / filename)
        plt.close(fig)

    core_frames = [0, 7, 12, 17]
    if int(analysis["worst_report_frame"]) not in core_frames:
        core_frames.append(int(analysis["worst_report_frame"]))
    core = []
    for frame in core_frames:
        fn = f"F{frame:02d}"
        core.append({"frame": frame,
                     "reason": "largest absolute directed-pair delta J&F" if frame == analysis["worst_report_frame"] else "fixed protocol frame",
                     "worst_pair": analysis["worst_report_pair"] if frame == analysis["worst_report_frame"] else None,
                     "six_column": f"six_column/{fn}.png", "differences": f"differences/{fn}.png"})
    (qualitative / "core_frames.json").write_text(json.dumps(core, indent=2) + "\n", encoding="utf-8")

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    video_path = qualitative / f"{sequence}_six_column_overlay.mp4"
    command = [ffmpeg, "-y", "-framerate", str(args.fps), "-i", str(qualitative / "six_column" / "F%02d.png"),
               "-frames:v", "18", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(video_path)]
    completed = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    (qualitative / "video_encode.log").write_text(completed.stdout, encoding="utf-8")
    if completed.returncode != 0 or not video_path.is_file() or video_path.stat().st_size == 0:
        raise RuntimeError(f"Video encoding failed; see {qualitative / 'video_encode.log'}")
    decoded = subprocess.run([ffmpeg, "-hide_banner", "-i", str(video_path), "-f", "null", "-"],
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    decoded_counts = [int(value) for value in re.findall(r"frame=\s*(\d+)", decoded.stderr)]
    decoded_frames = decoded_counts[-1] if decoded_counts else 0
    validation = {"status": "PASS" if decoded.returncode == 0 and decoded_frames == 18 else "FAIL",
                  "returncode": decoded.returncode, "decoded_frames": decoded_frames,
                  "video_bytes": video_path.stat().st_size}
    (qualitative / "video_validation.json").write_text(json.dumps(validation, indent=2) + "\n", encoding="utf-8")
    if validation["status"] != "PASS":
        raise RuntimeError(f"Video decode validation failed: {validation}")
    files = [{"path": str(path.relative_to(qualitative)).replace("\\", "/"),
              "bytes": path.stat().st_size, "sha256": sha256(path)}
             for path in sorted(qualitative.rglob("*")) if path.is_file() and path.name != "visualization_manifest.json"]
    manifest = {
        "status": "PASS", "sequence": sequence, "frames": list(range(18)),
        "offline_after_timed_execution": True, "source_analysis_sha256": sha256(analysis_path),
        "source_frame_metrics_sha256": sha256(metrics_path), "core_frames": core_frames,
        "colors": {"prediction": "cyan", "gt": "yellow", "alpha": ALPHA,
                   "FP": "red", "FN": "blue", "M0-only": "orange", "M2-only": "magenta"},
        "panel_size": [PANEL_W, PANEL_H], "video": {"fps": args.fps, "frames": 18, "codec": "H.264"},
        "files": files,
    }
    (qualitative / "visualization_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                                              encoding="utf-8")
    print(json.dumps({"status": "PASS", "sequence": sequence, "six_column_frames": 18,
                      "difference_frames": 18, "curves": 3, "video": str(video_path),
                      "video_bytes": video_path.stat().st_size, "core_frames": core_frames}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
