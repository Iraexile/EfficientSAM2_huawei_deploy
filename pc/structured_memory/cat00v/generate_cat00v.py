"""CAT-00V: read-only, fully traceable visualization of frozen Phase-B P0 IDs.

No model inference, quality evaluation, or performance measurement is performed.
"""
from __future__ import annotations

import csv
import hashlib
import html
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
import statistics as st
import struct

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
SOURCE = REPO / "pc/structured_memory/v3_practical_u50/results/phase_b/raw/val/U50-S64"
CAT00 = REPO / "pc/structured_memory/cat00/evidence"
DATASET = REPO / "pc/structured_memory/v3_feasibility_first/manifests"
FIG = HERE / "figures"
PAGES = FIG / "per_frame"
ANIM = FIG / "animations"
SUMMARY = FIG / "summary"
EVIDENCE = HERE / "evidence"
for p in (PAGES, ANIM, SUMMARY, EVIDENCE):
    p.mkdir(parents=True, exist_ok=True)

FONT = ImageFont.load_default()
BG = "#111820"
PANEL = "#1b2632"
OFF = "#263442"
ON = "#48d7c6"
TEXT = "#edf5f7"
MUTED = "#9fb2bd"
ACCENT = "#ffcb66"
SELECTED_RGB = (72, 215, 198)
UNSELECTED_RGB = (38, 52, 66)
sha = lambda b: hashlib.sha256(b).hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


def rel(path: Path) -> str:
    return path.relative_to(HERE).as_posix()


def matrix(ids: list[int]) -> np.ndarray:
    a = np.zeros((16, 16), dtype=np.uint8)
    for block_id in ids:
        a[block_id // 16, block_id % 16] = 1
    return a


def components4(ids: list[int]) -> tuple[np.ndarray, list[list[int]]]:
    """Row-major first discovery; equal-size ties retain discovery order."""
    unseen = set(ids)
    labels = np.full((16, 16), -1, dtype=np.int16)
    groups = []
    while unseen:
        start = min(unseen)
        unseen.remove(start)
        stack = [start]
        group = []
        label = len(groups)
        while stack:
            block = stack.pop()
            group.append(block)
            r, c = divmod(block, 16)
            labels[r, c] = label
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                rr, cc = r + dr, c + dc
                nxt = rr * 16 + cc
                if 0 <= rr < 16 and 0 <= cc < 16 and nxt in unseen:
                    unseen.remove(nxt)
                    stack.append(nxt)
        groups.append(sorted(group))
    return labels, groups


def draw_grid(draw: ImageDraw.ImageDraw, ids: list[int], x: int, y: int, cell: int = 10,
              color_by_component: bool = False) -> None:
    labels, groups = components4(ids)
    largest = max(range(len(groups)), key=lambda i: (len(groups[i]), -i))
    palette = ["#ffcb66", "#f17c67", "#9b8afb", "#62b6f2", "#a5d66d", "#e783b8", "#68c9a8"]
    for block in range(256):
        r, c = divmod(block, 16)
        selected = block in ids
        if not selected:
            color = OFF
        elif not color_by_component:
            color = ON
        elif labels[r, c] == largest:
            color = ACCENT
        else:
            color = palette[(int(labels[r, c]) + 1) % len(palette)]
        x0, y0 = x + c * cell, y + r * cell
        draw.rectangle((x0, y0, x0 + cell - 2, y0 + cell - 2), fill=color)


def new_sheet(title: str, subtitle: str, frames: list[int], width: int = 940) -> tuple[Image.Image, ImageDraw.ImageDraw, dict]:
    top, row_h, col_w = 92, 230, 224
    image = Image.new("RGB", (width, top + 4 * row_h + 20), BG)
    draw = ImageDraw.Draw(image)
    draw.text((18, 15), title, fill=TEXT, font=FONT)
    draw.text((18, 37), subtitle, fill=MUTED, font=FONT)
    draw.text((18, 61), "Phase-B P0 | FP32 | 16x16 grid | row=id//16, col=id%16 | teal=selected", fill=ACCENT, font=FONT)
    return image, draw, {"top": top, "row_h": row_h, "col_w": col_w}


def page_image(seq: str, oid: int, frames: list[int], events: dict, page_no: int,
               component: bool = False) -> tuple[Image.Image, dict]:
    image, draw, layout = new_sheet(f"{seq} | object {oid} | page {page_no}",
                                    f"Observed frames: {', '.join(map(str, frames))}; 4 rows = layers 0..3", frames)
    cells = {}
    for row, layer in enumerate(range(4)):
        for col, frame in enumerate(frames):
            x = 18 + col * layout["col_w"]
            y = layout["top"] + row * layout["row_h"]
            draw.rectangle((x - 4, y - 4, x + 204, y + 226), fill=PANEL)
            event = events.get((seq, frame, oid, layer))
            if event is None:
                draw.text((x, y), f"F{frame} L{layer}: MISSING", fill="#ff7c7c", font=FONT)
                continue
            ids = event["block_ids"]
            draw.text((x, y), f"F{frame:05d}  L{layer}  selected={len(ids)}", fill=TEXT, font=FONT)
            gx, gy = x + 2, y + 24
            draw_grid(draw, ids, gx, gy, cell=12, color_by_component=component)
            draw.text((x, y + 216), f"IDs SHA256 {event['block_ids_sha256'][:12]}...", fill=MUTED, font=FONT)
            cells[f"{frame}:{layer}"] = {"grid_x": gx, "grid_y": gy, "cell": 12}
    return image, cells


def verify_page(path: Path, seq: str, oid: int, frames: list[int], events: dict, cells: dict) -> int:
    """Verify every one of the 256 grid centers for every event on this page."""
    im = Image.open(path).convert("RGB")
    checked = 0
    for frame in frames:
        for layer in range(4):
            event = events[(seq, frame, oid, layer)]
            spec = cells[f"{frame}:{layer}"]
            expected = matrix(event["block_ids"])
            for block in range(256):
                r, c = divmod(block, 16)
                px = im.getpixel((spec["grid_x"] + c * spec["cell"] + 2,
                                  spec["grid_y"] + r * spec["cell"] + 2))
                wanted = SELECTED_RGB if expected[r, c] else UNSELECTED_RGB
                if px != wanted:
                    raise AssertionError(f"Pixel mismatch {path} F{frame} O{oid} L{layer} block {block}: {px} != {wanted}")
                checked += 1
    return checked


def heat_color(v: float) -> tuple[int, int, int]:
    # Perceptually simple dark-blue -> teal -> yellow scale; no importance semantics beyond frequency.
    stops = [(0.0, (17, 24, 32)), (0.25, (35, 76, 116)), (0.5, (41, 148, 153)),
             (0.75, (118, 201, 139)), (1.0, (255, 220, 105))]
    for (a, ca), (b, cb) in zip(stops, stops[1:]):
        if a <= v <= b:
            t = (v - a) / (b - a)
            return tuple(round(ca[i] + t * (cb[i] - ca[i])) for i in range(3))
    return stops[-1][1]


def heatmap_image(title: str, freq: np.ndarray, samples: int) -> Image.Image:
    im = Image.new("RGB", (330, 410), BG)
    d = ImageDraw.Draw(im)
    d.text((14, 14), title, fill=TEXT, font=FONT)
    d.text((14, 36), f"Mean selection frequency; n={samples} observed frames", fill=MUTED, font=FONT)
    d.text((14, 55), "Phase-B P0 / FP32; not attention weight", fill=ACCENT, font=FONT)
    for r in range(16):
        for c in range(16):
            x, y = 14 + c * 18, 86 + r * 18
            d.rectangle((x, y, x + 16, y + 16), fill=heat_color(float(freq[r, c])))
    for i in range(101):
        d.line((14 + i * 2, 382, 14 + i * 2, 391), fill=heat_color(i / 100))
    d.text((14, 394), "0", fill=MUTED, font=FONT)
    d.text((205, 394), "1", fill=MUTED, font=FONT)
    return im


def main() -> None:
    with (DATASET / "dataset_manifest.csv").open(encoding="utf-8", newline="") as f:
        manifest = {r["sequence"]: r for r in csv.DictReader(f) if r["subset"] == "val" and r["status"] == "PASS"}
    assert len(manifest) == 30 and sum(int(r["object_count"]) for r in manifest.values()) == 61
    with (CAT00 / "topology_events.csv").open(encoding="utf-8", newline="") as f:
        topology_rows = list(csv.DictReader(f))
    topology = {(r["sequence"], int(r["frame"]), int(r["object_id"]), int(r["layer"])): r for r in topology_rows}
    fixed_provenance = json.loads((CAT00 / "provenance.json").read_text(encoding="utf-8"))
    prior_hashes = {r["sequence"]: r for r in fixed_provenance["per_video"]}

    events, per_video, source_events = {}, [], {}
    canonical_source = None
    for seq in sorted(manifest):
        folder = SOURCE / seq
        raw = (folder / "selection_events.json").read_bytes()
        task_bytes = (folder / "task.json").read_bytes()
        summary_bytes = (folder / "run_summary.json").read_bytes()
        task = json.loads(task_bytes)
        summary = json.loads(summary_bytes)
        data = json.loads(raw)
        assert task == summary["task"] and summary["status"] == "PASS" and all(summary["checks"].values())
        assert task["config_id"] == "U50-S64" and task["subset"] == "val" and task["sequence"] == seq
        assert task["budgets"] == [128] * 4 and task["frame_count"] == int(manifest[seq]["frame_count"])
        assert task["object_ids"] == [int(x) for x in manifest[seq]["first_frame_object_ids"].split(";")]
        assert task["input_manifest_sha256"] == sha((DATASET / "dataset_manifest.json").read_bytes())
        if canonical_source is None:
            canonical_source = task["source_sha256"]
        assert task["source_sha256"] == canonical_source
        observed = set()
        for e in data:
            frame, oid, layer = int(e["frame"]), int(e["object_id"]), int(e["layer"])
            key = (seq, frame, oid, layer)
            ids = e["block_ids"]
            assert key not in observed
            observed.add(key)
            assert e["event"] == "condition_select" and e["method"] == "S64"
            assert e["selector_query_count"] == 64 and e["block_budget"] == 128
            assert e["formal_compact_k_projection_repeated"] is True
            assert len(ids) == 128 and ids == sorted(set(ids)) and 0 <= ids[0] and ids[-1] < 256
            assert sha(struct.pack("<128q", *ids)) == e["block_ids_sha256"]
            assert key in topology and topology[key]["block_ids_sha256"] == e["block_ids_sha256"]
            assert int(matrix(ids).sum()) == 128
            events[key] = e
        expected = {(seq, f, o, l) for f in range(7, task["frame_count"]) for o in task["object_ids"] for l in range(4)}
        assert observed == expected
        assert len(data) == len(expected)
        assert sha(raw) == prior_hashes[seq]["selection_sha256"]
        assert sha(task_bytes) == prior_hashes[seq]["task_sha256"]
        source_events[seq] = data
        per_video.append({"sequence": seq, "frames": task["frame_count"], "objects": len(task["object_ids"]),
                          "events": len(data), "selection_sha256": sha(raw), "task_sha256": sha(task_bytes),
                          "run_summary_sha256": sha(summary_bytes)})
    assert len(events) == 14228 and set(events) == set(topology)

    validation = {
        "status": "PASS", "protocol": "CAT-00V/1", "source_protocol": "Phase-B P0 / U50-S64 / FP32",
        "source_archive_commit": "ef3b0755dd73475fe58a8f9646f7cbaa2aaedf7a",
        "scientific_source_commit": "f90cda717d4eafdda9bf111e836a4f9cdbd51a59",
        "videos": 30, "objects": 61, "events": len(events), "unique_event_keys": len(events),
        "selected_blocks_per_event": 128, "grid_cells_checked_per_event": 256,
        "missing_events": 0, "duplicate_events": 0, "invalid_id_events": 0,
        "dataset_manifest_sha256": sha((DATASET / "dataset_manifest.json").read_bytes()),
        "topology_key_alignment": True, "event_id_sha256_alignment": True,
        "per_video": per_video, "no_model_inference": True, "no_performance_measurement": True,
        "pixel_verification": "pending"
    }
    write_json(EVIDENCE / "source_audit.json", validation)

    index_rows, page_registry, animation_registry, heatmap_registry = [], [], [], []
    pixel_checks = 0
    grouped = defaultdict(list)
    for (seq, frame, oid, layer), event in events.items():
        grouped[(seq, oid)].append(frame)
    for (seq, oid) in sorted(grouped):
        frames = sorted(set(grouped[(seq, oid)]))
        safe = f"{seq}__o{oid}"
        # Full contact sheets: four observed frames x four layers per page.
        for page_no, start in enumerate(range(0, len(frames), 4), 1):
            page_frames = frames[start:start + 4]
            path = PAGES / seq / f"object_{oid}" / f"page_{page_no:04d}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            im, cells = page_image(seq, oid, page_frames, events, page_no)
            im.save(path, optimize=True)
            pixel_checks += verify_page(path, seq, oid, page_frames, events, cells)
            page_registry.append({"sequence": seq, "object_id": oid, "page": page_no,
                                  "frames": page_frames, "path": rel(path)})
        # Four-layer animation, true observed frame order.
        anim_frames = []
        for frame in frames:
            im, _ = page_image(seq, oid, [frame], events, 1)
            anim_frames.append(im.crop((0, 0, 244, im.height)).convert("P", palette=Image.Palette.ADAPTIVE, colors=64))
        anim_path = ANIM / f"{safe}.gif"
        anim_frames[0].save(anim_path, save_all=True, append_images=anim_frames[1:], duration=350,
                            loop=0, disposal=2, optimize=False)
        animation_registry.append({"sequence": seq, "object_id": oid, "frames": frames, "path": rel(anim_path)})
        # Time-average selection-frequency heatmaps, one per object and layer.
        for layer in range(4):
            stack = np.stack([matrix(events[(seq, f, oid, layer)]["block_ids"]) for f in frames])
            freq = stack.mean(axis=0)
            assert np.isclose(freq.sum(), 128)
            path = SUMMARY / "heatmaps" / seq / f"object_{oid}__layer_{layer}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            heatmap_image(f"{seq} | O{oid} | L{layer}", freq, len(frames)).save(path, optimize=True)
            heatmap_registry.append({"sequence": seq, "object_id": oid, "layer": layer,
                                     "observed_frames": len(frames), "path": rel(path)})
        for frame in frames:
            page_no = frame and (frames.index(frame) // 4 + 1)
            page_path = PAGES / seq / f"object_{oid}" / f"page_{page_no:04d}.png"
            for layer in range(4):
                e = events[(seq, frame, oid, layer)]
                index_rows.append({"sequence": seq, "frame": frame, "object_id": oid, "layer": layer,
                                   "block_ids_sha256": e["block_ids_sha256"],
                                   "contact_sheet": rel(page_path), "page": page_no,
                                   "page_column": frames.index(frame) % 4, "layer_row": layer,
                                   "animation": rel(anim_path),
                                   "heatmap": rel(SUMMARY / "heatmaps" / seq / f"object_{oid}__layer_{layer}.png")})
        print(f"rendered {seq} O{oid}: {len(frames)} frames", flush=True)

    assert pixel_checks == 14228 * 256
    validation["pixel_verification"] = {"status": "PASS", "grid_centers_checked": pixel_checks,
                                       "method": "Reopen every contact sheet; compare all 256 cell-center RGB values with source ID matrix."}
    write_json(EVIDENCE / "source_audit.json", validation)
    with (EVIDENCE / "event_index.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(index_rows[0]))
        w.writeheader()
        w.writerows(sorted(index_rows, key=lambda r: (r["sequence"], r["object_id"], r["frame"], r["layer"])))
    write_json(EVIDENCE / "navigation.json", {"pages": page_registry, "animations": animation_registry,
                                               "heatmaps": heatmap_registry})

    # Representative cases selected only from pre-existing CAT-00 metrics, before visual inspection.
    eligible_cases = []
    for key, row in topology.items():
        eligible_cases.append({"key": key, **row})
    def event_case(row, category, rule):
        key = row["key"]
        seq, frame, oid, layer = key
        e = events[key]
        path = SUMMARY / "representative" / f"{category}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        im, _ = page_image(seq, oid, [frame], events, 1, component=True)
        # Re-render one event with components, large and labeled.
        out = Image.new("RGB", (620, 300), BG)
        d = ImageDraw.Draw(out)
        d.text((14, 12), f"{category}: {seq} F{frame} O{oid} L{layer}", fill=TEXT, font=FONT)
        d.text((14, 34), rule, fill=MUTED, font=FONT)
        d.text((14, 55), "Yellow=largest 4-neighbor component; other colors=components, not weights", fill=ACCENT, font=FONT)
        draw_grid(d, e["block_ids"], 20, 88, cell=12, color_by_component=False)
        draw_grid(d, e["block_ids"], 320, 88, cell=12, color_by_component=True)
        out.save(path, optimize=True)
        return {"category": category, "sequence": seq, "frame": frame, "object_id": oid, "layer": layer,
                "selection_rule": rule, "path": rel(path), "block_ids_sha256": e["block_ids_sha256"],
                "components4": int(row["components4"]), "largest4_share": float(row["largest4_share"]),
                "row_runs": int(row["row_runs"]), "mean_run": float(row["mean_run"]),
                "temporal_jaccard_prev": float(row["temporal_jaccard_prev"]) if row["temporal_jaccard_prev"] else None}
    compact = max(eligible_cases, key=lambda r: (float(r["largest4_share"]), -int(r["components4"]), r["key"]))
    fragmented = min(eligible_cases, key=lambda r: (float(r["largest4_share"]), -int(r["components4"]), r["key"]))
    row_run = max(eligible_cases, key=lambda r: (float(r["mean_run"]), -int(r["row_runs"]), r["key"]))
    temporal_pool = [r for r in eligible_cases if r["temporal_jaccard_prev"]]
    temporal = min(temporal_pool, key=lambda r: (float(r["temporal_jaccard_prev"]), r["key"]))
    representatives = [event_case(compact, "compact", "Preselected: maximum largest4_share; tie: fewer components."),
                       event_case(fragmented, "fragmented", "Preselected: minimum largest4_share; tie: more components."),
                       event_case(row_run, "row_run", "Preselected: maximum mean_run; tie: fewer row_runs."),
                       event_case(temporal, "temporal_change", "Preselected: minimum previous-frame Jaccard.")]
    write_json(EVIDENCE / "representative_cases.json", representatives)

    # Video overviews: first/middle/last observed frame for every object, all layers.
    for seq in sorted(manifest):
        objects = [int(x) for x in manifest[seq]["first_frame_object_ids"].split(";")]
        selected_by_object = {}
        for oid in objects:
            fs = sorted(set(grouped[(seq, oid)]))
            selected_by_object[oid] = sorted(set([fs[0], fs[len(fs)//2], fs[-1]]))
        width, row_h, col_w = 940, 205, 224
        rows = sum(len(v) for v in selected_by_object.values())
        im = Image.new("RGB", (width, 90 + rows * row_h + 20), BG)
        d = ImageDraw.Draw(im)
        d.text((16, 14), f"{seq} | representative observed frames | all objects and layers", fill=TEXT, font=FONT)
        d.text((16, 38), "First / middle / last per object; duplicates removed; columns=layers 0..3", fill=MUTED, font=FONT)
        d.text((16, 60), "Phase-B P0 / FP32; teal=selected", fill=ACCENT, font=FONT)
        row = 0
        for oid, fs in selected_by_object.items():
            for frame in fs:
                for layer in range(4):
                    x, y = 16 + layer * col_w, 90 + row * row_h
                    d.text((x, y), f"O{oid} F{frame:05d} L{layer}", fill=TEXT, font=FONT)
                    draw_grid(d, events[(seq, frame, oid, layer)]["block_ids"], x, y + 20, cell=12)
                row += 1
        path = SUMMARY / "video_overviews" / f"{seq}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        im.save(path, optimize=True)

    # Global four-layer frequency maps and tier/class summary tables.
    global_paths = []
    for layer in range(4):
        keys = [k for k in events if k[3] == layer]
        freq = np.stack([matrix(events[k]["block_ids"]) for k in keys]).mean(axis=0)
        path = SUMMARY / f"global_layer_{layer}_frequency.png"
        heatmap_image(f"Val30 | all objects | L{layer}", freq, len(keys)).save(path, optimize=True)
        global_paths.append(rel(path))
    case_manifest = json.loads((CAT00 / "case_manifest.json").read_text(encoding="utf-8"))
    tier_map = {v["sequence"]: v for v in case_manifest["selected_videos"]}
    layer_stats = []
    for layer in range(4):
        rows = [topology[k] for k in events if k[3] == layer]
        layer_stats.append({"layer": layer, "events": len(rows),
                            "components4_mean": st.mean(int(r["components4"]) for r in rows),
                            "largest4_share_mean": st.mean(float(r["largest4_share"]) for r in rows),
                            "row_runs_mean": st.mean(int(r["row_runs"]) for r in rows),
                            "temporal_jaccard_mean": st.mean(float(r["temporal_jaccard_prev"]) for r in rows if r["temporal_jaccard_prev"]),
                            "layer_jaccard_mean": (st.mean(float(r["layer_jaccard_prev"]) for r in rows if r["layer_jaccard_prev"])
                                                   if any(r["layer_jaccard_prev"] for r in rows) else None)})
    tier_stats = []
    for tier in ("low", "mid", "high"):
        videos = [s for s, v in tier_map.items() if v["tier"] == tier]
        for object_class in ("single", "multi"):
            vs = [s for s in videos if tier_map[s]["class"] == object_class]
            rows = [topology[k] for k in events if k[0] in vs]
            tier_stats.append({"tier": tier, "object_class": object_class, "videos": vs, "events": len(rows),
                               "components4_mean": st.mean(int(r["components4"]) for r in rows),
                               "largest4_share_mean": st.mean(float(r["largest4_share"]) for r in rows),
                               "row_runs_mean": st.mean(int(r["row_runs"]) for r in rows)})
    write_json(EVIDENCE / "qualitative_metrics.json", {"layer_stats": layer_stats, "tier_stats": tier_stats,
                                                        "global_layer_frequency_maps": global_paths})

    # Standalone file:// browser; metadata is JavaScript, not fetched JSON.
    videos_js = defaultdict(lambda: defaultdict(list))
    for p in page_registry:
        videos_js[p["sequence"]][str(p["object_id"])].append(p)
    anim_map = {(a["sequence"], str(a["object_id"])): a for a in animation_registry}
    heat_map = {(h["sequence"], str(h["object_id"]), h["layer"]): h for h in heatmap_registry}
    browser_data = {"pages": videos_js, "animations": {f"{k[0]}|{k[1]}": v for k, v in anim_map.items()},
                    "heatmaps": {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in heat_map.items()},
                    "overviews": {s: rel(SUMMARY / "video_overviews" / f"{s}.png") for s in sorted(manifest)}}
    (HERE / "data.js").write_text("window.CAT00V = " + json.dumps(browser_data, ensure_ascii=False) + ";\n", encoding="utf-8", newline="\n")
    doc = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>CAT-00V 离线浏览</title>
<style>body{font:15px system-ui;background:#111820;color:#edf5f7;margin:24px}select,a,button{font:inherit}select{background:#263442;color:#edf5f7;padding:6px}a{color:#48d7c6}img{max-width:100%;margin-top:16px;border:1px solid #334455}.note{color:#9fb2bd}.links>*{margin-right:18px}</style>
<h1>CAT-00V · Val30 Block 选择分布</h1><p class="note">Phase-B P0 / FP32；14,228 条事件；仅选择 ID 可视化，不表示注意力权重、分割质量或性能。</p>
<label>视频 <select id="v"></select></label> <label>对象 <select id="o"></select></label> <label>分页 <select id="p"></select></label>
<p class="links"><a id="anim" target="_blank">四层时间动画</a><a id="over" target="_blank">视频代表帧总览</a><span id="heat"></span></p>
<div id="range" class="note"></div><img id="page"><p><a href="CAT00V_REPORT.md">研究报告</a> · <a href="evidence/event_index.csv">全事件索引</a> · <a href="evidence/source_audit.json">覆盖与像素验证</a></p>
<script src="data.js"></script><script>
const D=window.CAT00V,v=document.querySelector('#v'),o=document.querySelector('#o'),p=document.querySelector('#p'),img=document.querySelector('#page');
function fill(sel,vals){sel.innerHTML='';vals.forEach(x=>sel.add(new Option(x,x)))}fill(v,Object.keys(D.pages).sort());
function objects(){fill(o,Object.keys(D.pages[v.value]).sort((a,b)=>a-b));pages()}function pages(){fill(p,D.pages[v.value][o.value].map(x=>x.page));show()}
function show(){let q=D.pages[v.value][o.value][p.selectedIndex];if(!q)return;img.src=q.path;document.querySelector('#range').textContent='真实观测帧：'+q.frames.join(', ')+'；每页四行对应 Layer 0–3。';document.querySelector('#anim').href=D.animations[v.value+'|'+o.value].path;document.querySelector('#over').href=D.overviews[v.value];document.querySelector('#heat').innerHTML=[0,1,2,3].map(l=>'<a target="_blank" href="'+D.heatmaps[v.value+'|'+o.value+'|'+l].path+'">L'+l+' 频率热力图</a>').join(' · ')}
v.onchange=objects;o.onchange=pages;p.onchange=show;objects();
</script></html>"""
    (HERE / "index.html").write_text(doc, encoding="utf-8", newline="\n")
    write_json(EVIDENCE / "generation_summary.json", {"contact_sheets": len(page_registry), "animations": len(anim_frames) and len(animation_registry),
                                                        "animation_frames": sum(len(a["frames"]) for a in animation_registry),
                                                        "heatmaps": len(heatmap_registry), "video_overviews": len(manifest),
                                                        "representative_cases": representatives, "event_rows": len(index_rows),
                                                        "all_images_derived_only_from_block_ids": True})
    print(json.dumps({"status": "PASS", "events": len(events), "pixel_checks": pixel_checks,
                      "pages": len(page_registry), "animations": len(animation_registry),
                      "heatmaps": len(heatmap_registry), "representatives": representatives}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
