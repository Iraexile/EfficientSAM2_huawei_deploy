"""Run the frozen P1 causal adapter with scoped instrumentation of Self SDPA."""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import nullcontext
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
SM = HERE.parent
MOVIES = ("dog", "drift-straight", "soapbox")
FRAMES = (60, 50, 99)
FROZEN = "f90cda717d4eafdda9bf111e836a4f9cdbd51a59"
FIRST = 7
LAYERS = tuple(range(4))
BASE = "p1"
CONTROL = "q100"


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    tmp.replace(path)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_ids(path, pairs):
    with path.open("wb") as handle, gzip.GzipFile(fileobj=handle, filename="", mtime=0, mode="wb") as stream:
        for pair in pairs:
            stream.write((json.dumps(pair, separators=(",", ":")) + "\n").encode("ascii"))


def prompt_view(dataset, private):
    view = private / "object1"
    index = {}
    for movie, count in zip(MOVIES, FRAMES):
        images = sorted((dataset / "JPEGImages/480p" / movie).glob("*.jpg"))
        annotations = sorted((dataset / "Annotations/480p" / movie).glob("*.png"))
        assert len(images) == len(annotations) == count and [p.stem for p in images] == [p.stem for p in annotations]
        target = view / "JPEGImages/480p" / movie
        target.mkdir(parents=True, exist_ok=True)
        for source in images:
            dest = target / source.name
            if not dest.exists():
                try:
                    os.link(source, dest)
                except OSError:
                    shutil.copyfile(source, dest)
            assert source == dest or os.path.samefile(source, dest) or sha(dest) == sha(source)
        assert sorted(p.name for p in target.glob("*.jpg")) == [p.name for p in images]
        first = view / "Annotations/480p" / movie / annotations[0].name
        first.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(annotations[0]) as image:
            original = np.asarray(image)
            mask = (original == 1).astype(np.uint8)
            assert mask.any()
            Image.fromarray(mask).save(first)
        index[movie] = {
            "jpeg": {p.name: sha(p) for p in images},
            "gt": {p.name: sha(p) for p in annotations},
            "object1_prompt_sha256": sha(first),
        }
    return view, index


def load_sources(workspace):
    pc = workspace / "pc"
    vendor = pc / "vendor/Efficient-SAM2"
    evaluator = pc / "vendor/davis2017-evaluation"
    sys.path[:0] = [str(SM / "v3_practical_u50/src"), str(pc / "structured_memory"),
                   str(vendor), str(evaluator), str(pc / "vendor/davis2017-evaluation-deps"),
                   str(SM / "rcr01")]
    import davis_runtime as adapter
    from davis2017 import metrics
    from experiment import q_map
    import sam2.modeling.sam2_base as sam2_base
    from build_model import window_bypass

    assert Path(adapter.__file__).resolve() == SM / "v3_practical_u50/src/davis_runtime.py"
    assert Path(sam2_base.__file__).resolve().is_relative_to(vendor)
    assert Path(adapter.p0.CKPT).resolve() == pc / "checkpoints/sam2.1_hiera_tiny.pt"
    local_files = [Path(adapter.p0.__file__), Path(adapter.p0.CKPT), Path(metrics.__file__)]
    local_files.extend(p for p in vendor.rglob("*") if p.suffix in (".py", ".yaml")
                       and p.relative_to(vendor).parts[0] in ("sam2", "build_model", "bypass"))
    assets = {p.relative_to(workspace).as_posix(): sha(p) for p in sorted(local_files)}
    historical = json.loads((SM / "cfa00/evidence/sample_manifest.json").read_text(encoding="utf-8"))
    # The fixed replay manifest carries the actual checkpoint hash. Compare to that evidence.
    observed = assets["pc/checkpoints/sam2.1_hiera_tiny.pt"]
    def checkpoint_hashes(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key == "checkpoint" and isinstance(item, str) and len(item) == 64:
                    yield item
                else:
                    yield from checkpoint_hashes(item)
        elif isinstance(value, list):
            for item in value:
                yield from checkpoint_hashes(item)
    expected = set(checkpoint_hashes(historical))
    if expected:
        assert expected == {observed}, (expected, observed)
    return adapter, metrics, q_map, sam2_base, window_bypass, assets, sorted(expected)


class Trace:
    def __init__(self, adapter, q_map, sam2_base, vendor, mode, layers):
        self.adapter, self.sam2, self.vendor = adapter, sam2_base, vendor
        self.mode, self.layers = mode, layers
        self.orig_selector = adapter.install_sampled_selector
        self.orig_topk_mask = sam2_base.get_topk_mask
        self.frame = None
        self.smr_rank = defaultdict(list)
        self.calls, self.control = [], {}
        self.kernel = None
        self.mapping = None
        if mode in ("q50", "q75"):
            keep, inverse = q_map(None, mode)
            self.mapping = keep.cuda(), inverse.cuda()
        elif mode == CONTROL:
            identity = torch.arange(4096, device="cuda")
            self.mapping = identity, identity

    def __enter__(self):
        self.adapter.install_sampled_selector = self.install
        self.sam2.get_topk_mask = self.topk_mask
        return self

    def __exit__(self, *_):
        self.adapter.install_sampled_selector = self.orig_selector
        self.sam2.get_topk_mask = self.orig_topk_mask

    def topk_mask(self, scores, k):
        """Record the actual transient SMR ranking from the original topk."""
        assert self.frame is not None and scores.numel() == 4096 and k == 204
        original = torch.topk
        indices = []
        def observed(*args, **kwargs):
            result = original(*args, **kwargs)
            indices.append(result.indices)
            return result
        torch.topk = observed
        try:
            mask = self.orig_topk_mask(scores, k)
        finally:
            torch.topk = original
        assert len(indices) == 1
        self.smr_rank[int(self.frame["frame"])].append(indices[0].tolist())
        return mask

    def install(self, predictor, **kwargs):
        self.frame = kwargs["frame_state"]
        restore_selector = self.orig_selector(predictor, **kwargs)
        originals = []
        for index, layer in enumerate(predictor.memory_attention.layers):
            module = layer.self_attn
            assert type(module) is self.vendor.WB_RoPEAttention_sa
            original = module.forward
            module.forward = self.self_wrapper(module, original, index)
            originals.append((module, original))

        def restore():
            for module, original in originals:
                module.forward = original
            restore_selector()
        return restore

    def self_wrapper(self, module, original, layer):

        def wrapper(*args, **kwargs):
            frame = int(self.frame["frame"])
            if frame < FIRST:
                return original(*args, **kwargs)
            mapping = self.mapping if layer in self.layers else None
            expected = len(mapping[0]) if mapping else 4096
            profile = (self.kernel is None and layer == self.layers[0])
            original_sdpa = F.scaled_dot_product_attention
            shapes, projection_shapes = [], []

            def record_and_restore(_module, args, projected):
                projection_shapes.append(args[0].shape[1])
                return projected.index_select(1, mapping[1]) if mapping else None
            def rectangular(q, k, v, *rest, **kw):
                assert q.dtype == k.dtype == v.dtype == torch.float32 and q.device.type == "cuda"
                assert q.shape == k.shape == v.shape == (1, 1, 4096, 256)
                assert not rest and kw == {"dropout_p": 0.0}
                if mapping:
                    keep = mapping[0]
                    q = q.index_select(2, keep)
                shapes.append((q.shape[2], k.shape[2], v.shape[2]))
                context = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) if profile else nullcontext()
                with context as profiler:
                    result = original_sdpa(q, k, v, **kw)
                if profile:
                    self.kernel = [event.key for event in profiler.key_averages()
                                   if "scaled_dot_product" in event.key]
                    assert len(self.kernel) >= 2, self.kernel
                return result

            handle = module.out_proj.register_forward_hook(record_and_restore)
            F.scaled_dot_product_attention = rectangular
            try:
                result = original(*args, **kwargs)
            finally:
                F.scaled_dot_product_attention = original_sdpa
                handle.remove()
            assert projection_shapes == [expected] and shapes == [(expected, 4096, 4096)]
            assert result[0].shape == (1, 4096, 256)
            self.calls.append(dict(frame=frame, layer=layer, nq=expected, nk=4096, nv=4096,
                                   output_tokens=4096, output_projection_tokens=expected, output_projections=1))
            if frame == FIRST and self.mode in (BASE, CONTROL):
                self.control[f"self_l{layer}"] = result[0].detach().cpu().numpy().copy()
            return result
        return wrapper


def inference(args, adapter, metrics, q_map, sam2_base, vendor, view, public):
    result_dir = public / args.mode / args.movie
    result_dir.mkdir(parents=True, exist_ok=True)
    private = args.private / args.mode / args.movie
    private.mkdir(parents=True, exist_ok=True)
    layers = (args.layer,) if args.layer is not None else LAYERS
    control = args.mode == CONTROL
    with Trace(adapter, q_map, sam2_base, vendor, args.mode, layers) as trace:
        result = adapter.run_video(
            config_id="U50-S64-P1", subset="train", sequence=args.movie, davis_root=view,
            prediction_root=private / "predictions",
            max_frame_num_to_track=FIRST if control else None)
    names = result["frame_names"]
    assert result["object_ids"] == [1]
    assert len(names) == (FIRST + 1 if control else FRAMES[MOVIES.index(args.movie)])
    expected_frames = range(FIRST, len(names))
    assert {(p["frame"], p["layer"]) for p in trace.calls} == {(f,l) for f in expected_frames for l in LAYERS}
    assert len(trace.calls) == len(expected_frames) * 4 and trace.kernel

    selected = {(row["frame"], row["layer"]): row["block_ids"] for row in result["events"]}
    assert len(selected) == len(expected_frames)*4
    ids = []
    for frame in sorted(trace.smr_rank):
        assert len(trace.smr_rank[frame]) == 4
        for layer in LAYERS:
            rank = trace.smr_rank[frame][layer]
            generated = np.flatnonzero(result["generated"][(frame, 0)][layer]).tolist()
            assert len(rank) == len(set(rank)) == 204 and sorted(rank) == generated
            fifo = result["consumed"].get((frame, 0, layer))
            ids.append(dict(frame=frame, layer=layer, s64_block_ids=selected.get((frame, layer)),
                            smr_top204_rank=rank, smr_generated_sorted=generated,
                            smr_fifo_gather_order=None if fifo is None else np.flatnonzero(fifo).tolist()))
    assert set(range(2, len(names))) == set(trace.smr_rank), sorted(trace.smr_rank)

    if args.mode in (BASE, CONTROL):
        np.savez(private / "control.npz", **trace.control,
                 logits=result["logits"][:FIRST+1],
                 memory=np.stack([result["memory"][f][0] for f in range(FIRST+1)]))
    rows = []
    masks = result["masks"][:, 0]
    baseline_path = args.baseline / BASE / args.movie / "masks.npy"
    reference = masks if args.mode == BASE else np.load(baseline_path)[:len(masks)]
    for f, (name, mask) in enumerate(zip(names, masks)):
        with Image.open(args.dataset / "Annotations/480p" / args.movie / f"{name}.png") as image:
            gt = np.asarray(image) == 1
        base_mask = reference[f]
        rows.append(dict(frame=f, frame_name=name, object_id=1,
                         scored=0 < f < len(names)-1 and not control,
                         active=f >= FIRST, J=float(metrics.db_eval_iou(gt, mask)),
                         F=float(metrics.db_eval_boundary(gt, mask)), gt_pixels=int(gt.sum()),
                         mask_pixels=int(mask.sum()), baseline_pixels=int(base_mask.sum()),
                         mask_difference_pixels=int(np.count_nonzero(mask ^ base_mask)),
                         mask_iou_to_baseline=float(metrics.db_eval_iou(base_mask, mask)),
                         logits_sha256=adapter.sha256_array(result["logits"][f, 0]),
                         memory_sha256=adapter.sha256_array(result["memory"][f][0])))
    np.save(private / "masks.npy", masks)
    write_csv(result_dir / "frames.csv", rows)
    write_csv(result_dir / "self_shapes.csv", trace.calls)
    write_ids(result_dir / "selection.jsonl.gz", ids)
    write_json(result_dir / "run.json", dict(
        completed=True, frames=len(rows), scope="independent F0 to final frame" if not control else "independent F0-F7",
        layers=list(layers), mode=args.mode, dispatch=trace.kernel,
        condition_memory_unmodified=result["condition_memory_unmodified"],
        condition_memory_sha256=result["condition_memory_sha256_before"]))
    print(f"COMPLETE {args.mode}/{args.movie}, frames={len(rows)}, SDPA={trace.kernel}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("workspace", "dataset", "private", "public"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--movie", required=True, choices=MOVIES)
    parser.add_argument("--mode", required=True, choices=(BASE, CONTROL, "q50", "q75"))
    parser.add_argument("--layer", choices=LAYERS, type=int)
    args = parser.parse_args()
    assert args.layer is None or args.mode == "q75"
    if args.layer is not None:
        args.public = args.public / f"L{args.layer}"
        args.private = args.private / f"L{args.layer}"
        # The caller uses the same dataset but the L0–L3 runs compare to the stage A baseline.
        source_private = args.private.parent
    else:
        source_private = args.private
    for attr in ("workspace", "dataset", "private", "public"):
        setattr(args, attr, getattr(args, attr).resolve())
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    assert torch.cuda.is_available()
    adapter, metrics, q_map, sam2_base, vendor, assets, expected = load_sources(args.workspace)
    view, data = prompt_view(args.dataset, source_private.resolve())
    args.public.mkdir(parents=True, exist_ok=True)
    identity = args.public / "inputs.json"
    if not identity.exists():
        write_json(identity, dict(dataset=data, local_asset_hashes=assets, expected_checkpoint=expected,
                                  torch=torch.__version__, cuda=torch.version.cuda,
                                  gpu=torch.cuda.get_device_name(), device_capability=list(torch.cuda.get_device_capability()),
                                  cudnn=torch.backends.cudnn.version(), dtype="float32",
                                  tf32=False, p1_source_commit=FROZEN))
    else:
        pinned = json.loads(identity.read_text(encoding="utf-8"))
        assert pinned["dataset"] == data and pinned["local_asset_hashes"] == assets
    args.baseline = source_private.resolve()
    inference(args, adapter, metrics, q_map, sam2_base, vendor, view, args.public)


if __name__ == "__main__":
    main()
