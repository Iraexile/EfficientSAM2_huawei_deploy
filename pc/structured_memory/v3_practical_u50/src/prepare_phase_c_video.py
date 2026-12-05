"""Prepare the preregistered eight-frame native causal video bundle and queue."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WORKSPACE = ROOT.parents[2]
REF = ROOT / "artifacts/phase_c_video/reference"
RECOVERED = ROOT / "artifacts/phase_c_video/recovered_inputs"
GRAPHS = ROOT / "artifacts/phase_c_video_models"
BUNDLE = ROOT / "artifacts/phase_c_video_bundle"
QUEUE = ROOT / "artifacts/phase_c_queue/video_dogagility_f00_f07"


def sha256(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def link(source: Path, destination: Path):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if destination.stat().st_size != source.stat().st_size:
            destination.unlink()
        else:
            return
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def remove_readonly(func, path, exc):
    Path(path).chmod(0o666)
    func(path)


def main():
    export_manifest = json.loads((ROOT / "results/phase_c/video/video_export_manifest.json").read_text(encoding="utf-8"))
    prompt_manifest = json.loads((GRAPHS / "F00_mask_prompt/manifest.json").read_text(encoding="utf-8"))
    recovery_manifest = json.loads((ROOT / "results/phase_c/video/input_recovery.json").read_text(encoding="utf-8"))
    if (export_manifest["status"] != "PASS" or prompt_manifest["status"] != "PASS"
            or recovery_manifest["status"] != "PASS" or not recovery_manifest["all_seven_shifted_checks_exact"]):
        raise RuntimeError("Video export or recovered-input validation is not PASS")
    if BUNDLE.exists():
        shutil.rmtree(BUNDLE, onexc=remove_readonly)
    models = BUNDLE / "models"
    shared = {
        "image_encoder.ms": WORKSPACE / "pc/outputs/ms/image_encoder.ms",
        "samheads_track.ms": WORKSPACE / "pc/outputs/ms/samheads_track.ms",
        "memenc_binarize.ms": WORKSPACE / "pc/outputs/ms/memenc_binarize.ms",
        "memenc_sigmoid.ms": WORKSPACE / "pc/outputs/ms/memenc_sigmoid.ms",
        "mask_prompt.ms": GRAPHS / "F00_mask_prompt/model.ms",
    }
    for name, source in shared.items():
        if not source.is_file():
            raise RuntimeError(f"Missing model {source}")
        link(source, models / name)
    for name in ("no_obj_ptr.bin", "const_maskmem_tpos_enc.bin", "const_obj_ptr_tpos_proj_w.bin",
                 "const_obj_ptr_tpos_proj_b.bin", "maskmem_pos_enc.bin"):
        link(WORKSPACE / "pc/outputs/ms" / name, models / name)
    for frame in range(1, 8):
        fn = f"F{frame:02d}"
        source = GRAPHS / fn
        if not (source / "model.ms").is_file():
            raise RuntimeError(f"Missing converted video graph {fn}")
        link(source / "model.ms", models / f"{fn}.ms")
        for ref in sorted(source.glob("ref_*.bin")):
            link(ref, models / fn / ref.name)
        for layer in range(4):
            link(source / f"input_{2 + 2 * layer}.bin", models / fn / f"ref_memory{layer}.bin")
            link(source / f"input_{3 + 2 * layer}.bin", models / fn / f"ref_memory_pos{layer}.bin")
    files = []
    for frame in range(8):
        fn = f"F{frame:02d}"
        source = REF / fn
        target = BUNDLE / "inputs" / fn
        target.mkdir(parents=True, exist_ok=True)
        arrays = {
            "image": np.load(RECOVERED / fn / "image.npy", allow_pickle=False),
            "mask_logits": np.load(source / "mask_logits.npy", allow_pickle=False),
            "object_score_logits": np.load(source / "object_score_logits.npy", allow_pickle=False),
            # Raw FP32 output, before the BF16 rounding used by the causal bank.
            "memory_encoder": np.load(source / "memory_encoder_fp32.npy", allow_pickle=False),
        }
        if frame == 0:
            for name in ("fpn0", "fpn1", "fpn2"):
                arrays[name] = np.load(source / f"{name}.npy", allow_pickle=False)
        else:
            arrays["encoder_curr"] = np.load(source / "curr.npy", allow_pickle=False)
            arrays["encoder_curr_pos"] = np.load(source / "curr_pos.npy", allow_pickle=False)
        if frame == 0:
            # Legacy native filename retained for ABI compatibility; contents are
            # the original resized soft mask, not a thresholded binary mask.
            arrays["mask_binary"] = ((arrays["mask_logits"] + 10.0) / 20.0).astype(np.float32)
            arrays["obj_ptr"] = np.load(source / "obj_ptr.npy", allow_pickle=False)
        for name, array in arrays.items():
            if array.dtype != np.float32:
                array = array.astype(np.float32)
            path = target / f"{name}.bin"
            array.tofile(path)
            files.append({"path": str(path.relative_to(BUNDLE)).replace("\\", "/"),
                          "sha256": sha256(path), "shape": list(array.shape)})
    model_files = []
    for path in sorted(models.rglob("*")):
        if path.is_file():
            model_files.append({"path": str(path.relative_to(BUNDLE)).replace("\\", "/"),
                                "bytes": path.stat().st_size, "sha256": sha256(path)})
    manifest = {
        "status": "PASS", "suite": QUEUE.name, "kind": "video", "threads": 4,
        "backend": "MindSpore Lite CPU FP32", "sequence": "dog-agility", "subset": "train",
        "frames": "F0-F7", "short_clip_not_complete_sequence": True,
        "first_frame_ground_truth_only": True, "jpeg_decode_included": False,
        "mask_prompt_input": "original resized soft mask recovered as (mask_logits+10)/20; mask_binary.bin filename retained for native ABI",
        "native_timing_boundary": "bundle-ready cold native clip including builds, graph scheduling, tensor transfer and glue; excludes upload and JPEG decode",
        "smr_fifo": "F1 no update; F2-F7 updates, five entries maximum; applied to five history frames at F7",
        "inputs": files, "models": model_files,
        "source_reference_manifest_sha256": sha256(REF / "manifest.json"),
        "input_recovery_manifest_sha256": sha256(ROOT / "results/phase_c/video/input_recovery.json"),
        "video_export_manifest_sha256": sha256(ROOT / "results/phase_c/video/video_export_manifest.json"),
        "mask_prompt_manifest_sha256": sha256(GRAPHS / "F00_mask_prompt/manifest.json"),
    }
    (BUNDLE / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    queue_root = QUEUE.parent
    if queue_root.exists():
        for path in queue_root.iterdir():
            if path.is_dir() and path.name.startswith(("smoke_", "abba_", "memory_", "video_")):
                shutil.rmtree(path, onexc=remove_readonly)
            elif path.is_file() and path.name == "created.json":
                path.unlink()
            else:
                raise RuntimeError(f"Refusing to remove unrecognized queue entry: {path}")
    queue_root.mkdir(parents=True, exist_ok=True)
    for path in BUNDLE.rglob("*"):
        if path.is_file():
            link(path, QUEUE / path.relative_to(BUNDLE))
    cache_tag = sha256(BUNDLE / "manifest.json")
    (QUEUE / "suite.json").write_text(json.dumps({"kind": "video", "threads": 4, "cache_tag": cache_tag}) + "\n", encoding="utf-8")
    (QUEUE / "suite.txt").write_text("VIDEO dog-agility F0-F7\n", encoding="utf-8")
    (QUEUE.parent / "created.json").write_text(json.dumps({"status": "PASS", "group": "video", "created": [QUEUE.name], "cache_tag": cache_tag}, indent=2) + "\n")
    print(json.dumps({"status": "PASS", "suite": QUEUE.name, "cache_tag": cache_tag, "files": len(files) + len(model_files) + 1}, indent=2))


if __name__ == "__main__":
    main()
