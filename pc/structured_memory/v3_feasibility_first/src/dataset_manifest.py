"""Validate every DAVIS Train/Val frame and emit deterministic manifests."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from io_utils import sha256_file, write_csv, write_json


def relative(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def inspect_image(path: Path) -> tuple[tuple[int, int], str]:
    with Image.open(path) as image:
        image.load()
        return image.size, image.mode


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--davis-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "manifests")
    args = parser.parse_args()
    davis_root = args.davis_root.resolve()
    output_dir = args.output_dir

    videos = []
    frames = []
    for subset in ("train", "val"):
        list_path = davis_root / "ImageSets" / "2017" / f"{subset}.txt"
        list_sha256 = sha256_file(list_path)
        names = [line.strip() for line in list_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(names) != len(set(names)):
            raise RuntimeError(f"Duplicate sequence names in {list_path}")
        for sequence in names:
            image_dir = davis_root / "JPEGImages" / "480p" / sequence
            annotation_dir = davis_root / "Annotations" / "480p" / sequence
            image_paths = sorted(image_dir.glob("*.jpg"), key=lambda path: path.stem)
            annotation_paths = sorted(annotation_dir.glob("*.png"), key=lambda path: path.stem)
            errors = []
            if not image_paths:
                errors.append("no JPEG frames")
            image_stems = [path.stem for path in image_paths]
            annotation_stems = [path.stem for path in annotation_paths]
            missing_annotations = sorted(set(image_stems) - set(annotation_stems))
            extra_annotations = sorted(set(annotation_stems) - set(image_stems))
            if missing_annotations:
                errors.append(f"missing annotations: {missing_annotations}")
            if extra_annotations:
                errors.append(f"annotations without images: {extra_annotations}")

            first_object_ids = []
            video_frames = []
            for index, image_path in enumerate(image_paths):
                annotation_path = annotation_dir / f"{image_path.stem}.png"
                frame_errors = []
                width = height = None
                image_mode = annotation_mode = ""
                image_sha256 = annotation_sha256 = ""
                annotation_object_ids = []
                try:
                    (width, height), image_mode = inspect_image(image_path)
                    image_sha256 = sha256_file(image_path)
                except Exception as exc:
                    frame_errors.append(f"image decode/hash: {type(exc).__name__}: {exc}")
                if annotation_path.is_file():
                    try:
                        (annotation_width, annotation_height), annotation_mode = inspect_image(annotation_path)
                        annotation_sha256 = sha256_file(annotation_path)
                        with Image.open(annotation_path) as annotation_image:
                            labels = np.asarray(annotation_image)
                        if labels.ndim != 2:
                            frame_errors.append(f"annotation is not single-channel: shape={labels.shape}")
                        if width is not None and (annotation_width, annotation_height) != (width, height):
                            frame_errors.append(
                                f"size mismatch: image={(width, height)}, annotation={(annotation_width, annotation_height)}"
                            )
                        annotation_object_ids = sorted(
                            int(value) for value in np.unique(labels) if int(value) not in (0, 255)
                        )
                        if index == 0:
                            first_object_ids = annotation_object_ids
                    except Exception as exc:
                        frame_errors.append(f"annotation decode/hash: {type(exc).__name__}: {exc}")
                if index > 0 and first_object_ids:
                    unexpected = sorted(set(annotation_object_ids) - set(first_object_ids))
                    if unexpected:
                        frame_errors.append(f"object IDs absent from first frame: {unexpected}")
                errors.extend(f"{image_path.stem}: {error}" for error in frame_errors)
                frame = {
                    "subset": subset,
                    "sequence": sequence,
                    "frame_index": index,
                    "frame_name": image_path.stem,
                    "image_path": relative(image_path, davis_root),
                    "annotation_path": relative(annotation_path, davis_root) if annotation_path.is_file() else "",
                    "width": width,
                    "height": height,
                    "image_mode": image_mode,
                    "annotation_mode": annotation_mode,
                    "annotation_object_ids": ";".join(map(str, annotation_object_ids)),
                    "image_bytes": image_path.stat().st_size,
                    "annotation_bytes": annotation_path.stat().st_size if annotation_path.is_file() else 0,
                    "image_sha256": image_sha256,
                    "annotation_sha256": annotation_sha256,
                    "status": "PASS" if not frame_errors else "FAIL",
                    "errors": " | ".join(frame_errors),
                }
                frames.append(frame)
                video_frames.append(frame)

            videos.append(
                {
                    "subset": subset,
                    "sequence": sequence,
                    "official_list_path": relative(list_path, davis_root),
                    "official_list_sha256": list_sha256,
                    "frame_count": len(image_paths),
                    "annotation_count": len(annotation_paths),
                    "frame_names": ";".join(image_stems),
                    "width": video_frames[0]["width"] if video_frames else None,
                    "height": video_frames[0]["height"] if video_frames else None,
                    "resolution_is_constant": len({(f["width"], f["height"]) for f in video_frames}) == 1,
                    "first_frame_object_ids": ";".join(map(str, first_object_ids)),
                    "object_count": len(first_object_ids),
                    "image_bytes": sum(f["image_bytes"] for f in video_frames),
                    "annotation_bytes": sum(f["annotation_bytes"] for f in video_frames),
                    "status": "PASS" if not errors and first_object_ids else "FAIL",
                    "errors": " | ".join(errors) if errors else ("" if first_object_ids else "no first-frame object IDs"),
                    "frames": video_frames,
                }
            )
            print(f"{subset}/{sequence}: {len(image_paths)} frames, {len(first_object_ids)} objects, {videos[-1]['status']}", flush=True)

    expected_counts = {"train": 60, "val": 30}
    for subset, expected in expected_counts.items():
        actual = sum(video["subset"] == subset for video in videos)
        if actual != expected:
            raise RuntimeError(f"{subset}: expected {expected} videos, found {actual}")
    valid_train = [video for video in videos if video["subset"] == "train" and video["status"] == "PASS"]
    single = sorted(video["sequence"] for video in valid_train if video["object_count"] == 1)
    multiple = sorted(video["sequence"] for video in valid_train if video["object_count"] > 1)
    summary = {
        "davis_root": str(davis_root),
        "video_count": len(videos),
        "frame_count": len(frames),
        "status": "PASS" if all(video["status"] == "PASS" for video in videos) else "FAIL",
        "subsets": {},
        "development_smoke": {
            "selection_rule": "Lexicographically first valid Train video by object-count class; no model outputs used.",
            "single_object": single[0] if single else None,
            "multi_object": multiple[0] if multiple else None,
        },
    }
    for subset in ("train", "val"):
        selected = [video for video in videos if video["subset"] == subset]
        summary["subsets"][subset] = {
            "videos": len(selected),
            "frames": sum(video["frame_count"] for video in selected),
            "objects": sum(video["object_count"] for video in selected),
            "image_bytes": sum(video["image_bytes"] for video in selected),
            "annotation_bytes": sum(video["annotation_bytes"] for video in selected),
            "total_bytes": sum(video["image_bytes"] + video["annotation_bytes"] for video in selected),
            "failed_videos": [video["sequence"] for video in selected if video["status"] != "PASS"],
        }

    video_columns = [{key: value for key, value in video.items() if key != "frames"} for video in videos]
    write_csv(output_dir / "dataset_manifest.csv", video_columns)
    write_csv(output_dir / "frame_manifest.csv", frames)
    write_json(output_dir / "dataset_manifest.json", {"summary": summary, "videos": videos})
    write_json(output_dir / "dataset_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if summary["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
