"""Prepare isolated Phase C.1 E0/C2 causal bundles and diagnostic interventions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

import numpy as np

from prepare_phase_c_video import link, remove_readonly, sha256

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WORKSPACE = ROOT.parents[2]
RECOVERED = ROOT / "artifacts/phase_c_video/recovered_inputs"
OLD_REF = ROOT / "artifacts/phase_c_video/reference"
E0_REF = ROOT / "artifacts/phase_c1_video/e0_reference"
OLD_GRAPHS = ROOT / "artifacts/phase_c_video_models"
C1_GRAPHS = ROOT / "artifacts/phase_c1_video_models"
QUEUE_ROOT = ROOT / "artifacts/phase_c_queue"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("C0", "C2"), required=True)
    parser.add_argument("--injection", choices=("none", "f0-memory-encoder", "reference-memory", "frozen-memory-inputs"), default="none")
    args = parser.parse_args()
    ref = E0_REF if args.mode == "C0" else OLD_REF
    suite = f"video_c1_{args.mode.lower()}_{args.injection.replace('-', '_')}"
    bundle = ROOT / f"artifacts/phase_c1_bundles/{suite}"
    queue = QUEUE_ROOT / suite
    if bundle.exists():
        shutil.rmtree(bundle, onexc=remove_readonly)
    models = bundle / "models"
    shared = {
        "image_encoder.ms": WORKSPACE / "pc/outputs/ms/image_encoder.ms",
        "samheads_track.ms": WORKSPACE / "pc/outputs/ms/samheads_track.ms",
        "memenc_binarize.ms": WORKSPACE / "pc/outputs/ms/memenc_binarize.ms",
        "memenc_sigmoid.ms": WORKSPACE / "pc/outputs/ms/memenc_sigmoid.ms",
        "mask_prompt.ms": OLD_GRAPHS / "F00_mask_prompt/model.ms",
    }
    for name, source in shared.items():
        link(source, models / name)
    for name in ("no_obj_ptr.bin", "const_maskmem_tpos_enc.bin", "const_obj_ptr_tpos_proj_w.bin",
                 "const_obj_ptr_tpos_proj_b.bin", "maskmem_pos_enc.bin"):
        link(WORKSPACE / "pc/outputs/ms" / name, models / name)
    (models / "native_mode.txt").write_bytes((args.mode + "\n").encode("ascii"))
    for frame in range(1, 8):
        fn = f"F{frame:02d}"
        source = OLD_GRAPHS / fn if frame < 7 else C1_GRAPHS / args.mode / fn
        manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
        if manifest["status"] != "PASS":
            raise RuntimeError(f"Graph not PASS: {source}")
        if frame == 7:
            for row in manifest["ort_checks"]:
                if not (row.get("pass") is True or row.get("exact_equal") is True):
                    raise RuntimeError(f"F7 ORT check failed: {row}")
        link(source / "model.ms", models / f"{fn}.ms")
        for item in sorted(source.glob("ref_*.bin")):
            link(item, models / fn / item.name)
        for layer in range(4):
            ref_memory = source / f"input_{2 + 2 * layer}.bin"
            link(ref_memory, models / fn / f"ref_memory{layer}.bin")
            link(source / f"input_{3 + 2 * layer}.bin", models / fn / f"ref_memory_pos{layer}.bin")
            if args.injection == "reference-memory":
                link(ref_memory, models / fn / f"inject_memory{layer}.bin")
    files = []
    for frame in range(8):
        fn = f"F{frame:02d}"
        source = ref / fn
        target = bundle / "inputs" / fn
        target.mkdir(parents=True, exist_ok=True)
        arrays = {
            "image": np.load(RECOVERED / fn / "image.npy", allow_pickle=False),
            "mask_logits": np.load(source / "mask_logits.npy", allow_pickle=False),
            "object_score_logits": np.load(source / "object_score_logits.npy", allow_pickle=False),
            "memory_encoder": np.load(source / "memory_encoder_fp32.npy", allow_pickle=False),
            "memory_bank": np.load(ref / f"{fn}_memory_encoder_o0.npy", allow_pickle=False),
        }
        if frame == 0:
            arrays["mask_binary"] = ((arrays["mask_logits"] + 10.0) / 20.0).astype(np.float32)
            arrays["obj_ptr"] = np.load(source / "obj_ptr.npy", allow_pickle=False)
            if args.injection == "f0-memory-encoder":
                arrays["inject_memory_encoder"] = arrays["memory_encoder"]
            if args.injection == "frozen-memory-inputs":
                arrays["diag_pix_feat"] = np.load(source / "fpn2.npy", allow_pickle=False)
        else:
            arrays["encoder_curr"] = np.load(source / "curr.npy", allow_pickle=False)
            arrays["encoder_curr_pos"] = np.load(source / "curr_pos.npy", allow_pickle=False)
            if args.injection == "frozen-memory-inputs":
                arrays["diag_pix_feat"] = arrays["encoder_curr"][:, 0, :].T.reshape(1, 256, 64, 64)
        if args.injection == "frozen-memory-inputs":
            arrays["diag_mask"] = arrays["mask_logits"]
            arrays["diag_score"] = arrays["object_score_logits"]
        for name, array in arrays.items():
            array = np.asarray(array, dtype=np.float32)
            path = target / f"{name}.bin"
            array.tofile(path)
            files.append({"path": str(path.relative_to(bundle)).replace("\\", "/"),
                          "sha256": sha256(path), "shape": list(array.shape)})
    model_files = [{"path": str(path.relative_to(bundle)).replace("\\", "/"),
                    "bytes": path.stat().st_size, "sha256": sha256(path)}
                   for path in sorted(models.rglob("*")) if path.is_file()]
    manifest = {
        "status": "PASS", "suite": suite, "kind": "video", "threads": 4,
        "backend": "MindSpore Lite CPU FP32", "sequence": "dog-agility", "subset": "train",
        "frames": "F0-F7", "mode": args.mode, "diagnostic_injection": args.injection,
        "final_acceptance_eligible": args.injection == "none",
        "float_atol": 0.0001, "float_rtol": 0.0001, "bank_bits_exact": True,
        "protocol_sha256": sha256(ROOT / "configs/phase_c1_protocol.json"),
        "source_reference_manifest_sha256": sha256(ref / "manifest.json"),
        "inputs": files, "models": model_files,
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
    (queue / "suite.txt").write_text(f"VIDEO_C1 {args.mode} dog-agility F0-F7 injection={args.injection}\n", encoding="utf-8")
    (QUEUE_ROOT / "created.json").write_text(json.dumps({"status": "PASS", "created": [suite], "cache_tag": cache_tag}, indent=2) + "\n")
    print(json.dumps({"status": "PASS", "suite": suite, "cache_tag": cache_tag,
                      "final_acceptance_eligible": args.injection == "none"}, indent=2))


if __name__ == "__main__":
    main()
