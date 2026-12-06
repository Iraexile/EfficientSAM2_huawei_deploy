"""Prepare one reference-free Phase C.2 M0 or M2 18-frame native bundle."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WORKSPACE = ROOT.parents[2]
QUEUE_ROOT = ROOT / "artifacts/phase_c_queue"


def sha256(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def link(source: Path, destination: Path):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        destination.unlink()
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def remove_readonly(func, path, exc):
    Path(path).chmod(0o666)
    func(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sequence", default="dog-agility", choices=["dog-agility", "blackswan", "cows"])
    parser.add_argument("--run", required=True, choices=["M0", "M2"])
    args = parser.parse_args()
    base = ROOT / "artifacts/phase_c2" / args.sequence
    capture = json.loads((base / "capture_manifest.json").read_text(encoding="utf-8"))
    export = json.loads((ROOT / "results/phase_c2" / args.sequence / "export_manifest.json").read_text(encoding="utf-8"))
    if capture["status"] != "PASS" or export["status"] != "PASS" or export["graph_count"] != 28:
        raise RuntimeError("C.2 capture/export gate is not complete")
    suite = f"video_c2_{args.sequence.replace('-', '')}_{args.run.lower()}"
    bundle = ROOT / "artifacts/phase_c2_bundles" / suite
    queue = QUEUE_ROOT / suite
    if bundle.exists():
        shutil.rmtree(bundle, onexc=remove_readonly)
    models = bundle / "models"
    shared = {
        "image_encoder.ms": WORKSPACE / "pc/outputs/ms/image_encoder.ms",
        "samheads_track.ms": WORKSPACE / "pc/outputs/ms/samheads_track.ms",
        "memenc_binarize.ms": WORKSPACE / "pc/outputs/ms/memenc_binarize.ms",
        "memenc_sigmoid.ms": WORKSPACE / "pc/outputs/ms/memenc_sigmoid.ms",
        "mask_prompt.ms": ROOT / "artifacts/phase_c_video_models/F00_mask_prompt/model.ms",
    }
    for name, source in shared.items():
        if not source.is_file():
            raise RuntimeError(f"Missing shared model {source}")
        link(source, models / name)
    for name in ("no_obj_ptr.bin", "const_maskmem_tpos_enc.bin", "const_obj_ptr_tpos_proj_w.bin",
                 "const_obj_ptr_tpos_proj_b.bin", "maskmem_pos_enc.bin"):
        link(WORKSPACE / "pc/outputs/ms" / name, models / name)
    model_sources = {}
    for frame in range(1, 18):
        fn = f"F{frame:02d}"
        reference_run = "R0" if args.run == "M0" or frame < 7 else "R2"
        source = base / "models" / reference_run / fn
        if not (source / "model.ms").is_file():
            raise RuntimeError(f"Missing converted graph {source}")
        model_sources[fn] = reference_run
        link(source / "model.ms", models / f"{fn}.ms")
        for ref in sorted(source.glob("ref_*.bin")):
            link(ref, models / fn / ref.name)
        for layer in range(4):
            link(source / f"input_{2 + 2 * layer}.bin", models / fn / f"ref_memory{layer}.bin")
            link(source / f"input_{3 + 2 * layer}.bin", models / fn / f"ref_memory_pos{layer}.bin")
    reference_run = "R0" if args.run == "M0" else "R2"
    reference = base / "reference" / reference_run
    files = []
    for frame in range(18):
        fn = f"F{frame:02d}"
        source = reference / fn
        arrays = {
            "image": np.load(base / "recovered_inputs" / fn / "image.npy", allow_pickle=False),
            "mask_logits": np.load(source / "mask_logits.npy", allow_pickle=False),
            "object_score_logits": np.load(source / "object_score_logits.npy", allow_pickle=False),
            "memory_encoder": np.load(source / "memory_encoder_fp32.npy", allow_pickle=False),
            "memory_bank": np.load(reference / f"{fn}_memory_encoder_o0.npy", allow_pickle=False),
        }
        if frame == 0:
            arrays["mask_binary"] = ((arrays["mask_logits"] + 10.0) / 20.0).astype(np.float32)
            captured_obj_ptr = source / "obj_ptr.npy"
            legacy_obj_ptr = ROOT / "artifacts/phase_c_video/reference/F00/obj_ptr.npy"
            if captured_obj_ptr.is_file():
                arrays["obj_ptr"] = np.load(captured_obj_ptr, allow_pickle=False)
            elif args.sequence == "dog-agility" and legacy_obj_ptr.is_file():
                arrays["obj_ptr"] = np.load(legacy_obj_ptr, allow_pickle=False)
            else:
                raise RuntimeError(f"Missing sequence-matched F0 obj_ptr diagnostic for {args.sequence}")
        else:
            arrays["encoder_curr"] = np.load(source / "curr.npy", allow_pickle=False)
            arrays["encoder_curr_pos"] = np.load(source / "curr_pos.npy", allow_pickle=False)
        for name, array in arrays.items():
            array = np.asarray(array, dtype=np.float32)
            path = bundle / "inputs" / fn / f"{name}.bin"
            path.parent.mkdir(parents=True, exist_ok=True)
            array.tofile(path)
            files.append({"path": str(path.relative_to(bundle)).replace("\\", "/"),
                          "sha256": sha256(path), "shape": list(array.shape)})
    (models / "native_mode.txt").write_bytes(("C0\n" if args.run == "M0" else "C2\n").encode("ascii"))
    (models / "native_frames.txt").write_bytes(b"18\n")
    (models / "native_online_start.txt").write_bytes(b"7\n")
    (models / "phase_c2.txt").write_bytes(b"V3-MVP05-C2-cross-backend-numerical-robustness-v1\n")
    model_files = [{"path": str(path.relative_to(bundle)).replace("\\", "/"),
                    "bytes": path.stat().st_size, "sha256": sha256(path)}
                   for path in sorted(models.rglob("*")) if path.is_file()]
    manifest = {
        "status": "PASS", "suite": suite, "kind": "video", "threads": 4,
        "protocol": "V3-MVP05-C2-cross-backend-numerical-robustness-v1",
        "protocol_sha256": sha256(ROOT / "configs/phase_c2_protocol.json"),
        "backend": "MindSpore Lite CPU FP32", "sequence": args.sequence, "subset": "train",
        "frames": "F0-F17", "frame_count": 18, "run_id": args.run,
        "reference_run_for_diagnostics_only": reference_run,
        "model_source_runs": model_sources, "online_start_frame": 7,
        "online_frames": list(range(7, 18)) if args.run == "M2" else [],
        "first_frame_ground_truth_only": True, "reference_injection": False,
        "reference_writeback": False, "frozen_block_ids": False, "frozen_followup_memory": False,
        "native_timing_boundary": "bundle-ready cold 18-frame clip including builds, scheduling, tensor transfer and native glue; excludes upload/JPEG decode/offline visualization",
        "inputs": files, "models": model_files,
        "source_capture_manifest_sha256": sha256(base / "capture_manifest.json"),
        "source_export_manifest_sha256": sha256(ROOT / "results/phase_c2" / args.sequence / "export_manifest.json"),
    }
    (bundle / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if QUEUE_ROOT.exists():
        for path in QUEUE_ROOT.iterdir():
            if path.is_dir() and path.name.startswith(("smoke_", "abba_", "memory_", "video_")):
                shutil.rmtree(path, onexc=remove_readonly)
            elif path.is_file() and path.name == "created.json":
                path.unlink()
            else:
                raise RuntimeError(f"Unrecognized queue entry: {path}")
    for path in bundle.rglob("*"):
        if path.is_file():
            link(path, queue / path.relative_to(bundle))
    cache_tag = sha256(bundle / "manifest.json")
    (queue / "suite.json").write_text(json.dumps({"kind": "video", "threads": 4, "cache_tag": cache_tag}) + "\n", encoding="utf-8")
    (queue / "suite.txt").write_text(f"VIDEO {args.sequence} F0-F17 {args.run}\n", encoding="utf-8")
    (QUEUE_ROOT / "created.json").write_text(json.dumps({"status": "PASS", "created": [suite], "cache_tag": cache_tag}, indent=2) + "\n")
    print(json.dumps({"status": "PASS", "suite": suite, "cache_tag": cache_tag,
                      "files": len(files) + len(model_files) + 1}, indent=2))


if __name__ == "__main__":
    main()
