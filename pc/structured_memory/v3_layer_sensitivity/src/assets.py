"""Read-only historical asset locations and provenance helpers."""
from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
SM_ROOT = HERE.parent
ROOT = HERE.parents[2]
DYNAMIC_ROOT = SM_ROOT / "gpu_fine_profile" / "dynamic_models"
LAYER_IO_ROOT = SM_ROOT / "p1" / "layer_io"
P0_ROOT = SM_ROOT / "p0"
CHECKPOINT = ROOT / "pc" / "checkpoints" / "sam2.1_hiera_tiny.pt"
VIDEO = ROOT / "pc" / "golden" / "video18"

CASES = [
    (policy, frame, layer)
    for policy in ("topk", "mtp")
    for frame in (7, 12, 17)
    for layer in range(4)
]


def case_name(policy: str, frame: int, layer: int) -> str:
    return f"dynamic_{policy}_f{frame:03d}_l{layer}"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_array(array) -> str:
    return hashlib.sha256(array.tobytes(order="C")).hexdigest()


def load_case_status(policy: str, frame: int, layer: int) -> dict:
    path = DYNAMIC_ROOT / case_name(policy, frame, layer) / "status.json"
    return json.loads(path.read_text(encoding="utf-8"))


def environment() -> dict:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A",
        "gpu_capability": list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else "N/A",
        "gpu_memory_bytes": torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else 0,
        "torch_num_threads": torch.get_num_threads(),
        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "tf32_cudnn": torch.backends.cudnn.allow_tf32,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
    }
