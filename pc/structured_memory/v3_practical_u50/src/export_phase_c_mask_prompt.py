"""Export and validate the original F0 mask-prompt path for Phase C video smoke."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import onnxruntime as ort
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WORKSPACE = ROOT.parents[2]
SM = WORKSPACE / "pc" / "structured_memory"
VENDOR = WORKSPACE / "pc" / "vendor" / "Efficient-SAM2"
for path in (HERE, SM, VENDOR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import sam2.modeling.sam.transformer as transformer  # noqa: E402
from sam2.modeling.position_encoding import init_t_xy  # noqa: E402


def compute_axial_cis_real(dim, end_x, end_y, theta=10000.0):
    freqs_x = 1.0 / (theta ** (torch.arange(0, dim, 4)[: (dim // 4)].float() / dim))
    freqs_y = 1.0 / (theta ** (torch.arange(0, dim, 4)[: (dim // 4)].float() / dim))
    t_x, t_y = init_t_xy(end_x, end_y)
    angles = torch.cat([torch.outer(t_x, freqs_x), torch.outer(t_y, freqs_y)], dim=-1)
    return torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1)


def apply_rotary_enc_real(xq, xk, freqs_cis, repeat_freqs_k=False):
    def rotate(x, repeat=False):
        pairs = x.float().reshape(*x.shape[:-1], -1, 2)
        fc = freqs_cis.view([1] * (pairs.ndim - 3) + list(freqs_cis.shape))
        cos, sin = fc[..., 0], fc[..., 1]
        if repeat:
            count = pairs.shape[-3] // xq.shape[-3]
            cos = cos.repeat(*([1] * (cos.ndim - 2), count, 1))
            sin = sin.repeat(*([1] * (sin.ndim - 2), count, 1))
        x0, x1 = pairs[..., 0], pairs[..., 1]
        return torch.stack((x0 * cos - x1 * sin, x0 * sin + x1 * cos), dim=-1).flatten(-2).type_as(x)
    return rotate(xq), xk if xk.shape[-2] == 0 else rotate(xk, repeat_freqs_k)


transformer.compute_axial_cis = compute_axial_cis_real
transformer.apply_rotary_enc = apply_rotary_enc_real

_original_repeat_interleave = torch.repeat_interleave


def repeat_interleave_safe(x, repeats, dim=None, **kwargs):
    if torch.is_tensor(x) and dim is not None and int(repeats) >= 0:
        count = int(repeats)
        if count == 1:
            return x
        shape = list(x.shape)
        expanded = x.unsqueeze(dim + 1).expand(*shape[:dim + 1], count, *shape[dim + 1:])
        return expanded.flatten(dim, dim + 1)
    return _original_repeat_interleave(x, repeats, dim=dim, **kwargs)


torch.repeat_interleave = repeat_interleave_safe

import p0_smr_trace as p0  # noqa: E402
from export_b1 import np_metrics, sha256, write_json  # noqa: E402

REF = ROOT / "artifacts/phase_c_video/reference"
OUT = ROOT / "artifacts/phase_c_video_models/F00_mask_prompt"
NAMES = ["high_res_masks", "ious", "obj_ptr", "object_score_logits"]


def strip_inference_dropout(path: Path) -> int:
    """Remove exporter-emitted eval Dropout identities unsupported by MS Lite."""
    import onnx

    model = onnx.load(str(path))
    graph = model.graph
    replacements = {}
    kept = []
    for node in graph.node:
        if node.op_type != "Dropout":
            kept.append(node)
            continue
        if not node.input or not node.output or len(node.output) > 2:
            raise RuntimeError(f"Unexpected Dropout signature: {node}")
        if len(node.output) == 2:
            mask_name = node.output[1]
            if (any(mask_name in consumer.input for consumer in graph.node)
                    or any(mask_name == output.name for output in graph.output)):
                raise RuntimeError("Dropout mask output is used; refusing identity rewrite")
        replacements[node.output[0]] = node.input[0]
    removed = len(replacements)
    for consumer in kept:
        for index, name in enumerate(consumer.input):
            while name in replacements:
                name = replacements[name]
            consumer.input[index] = name
    for output in graph.output:
        while output.name in replacements:
            output.name = replacements[output.name]
    graph.ClearField("node")
    graph.node.extend(kept)
    onnx.checker.check_model(model)
    onnx.save(model, str(path))
    return removed


class MaskPromptGraph(nn.Module):
    def __init__(self, predictor):
        super().__init__()
        self.predictor = predictor

    def forward(self, backbone_features, fpn0, fpn1, mask_binary):
        # Exact used subset of _use_mask_as_output. The unused antialiased
        # low-res interpolation is intentionally omitted (unsupported by ONNX 17).
        high_res_masks = mask_binary.float() * 20.0 - 10.0
        ious = mask_binary.new_ones(mask_binary.size(0), 1).float()
        _, _, _, _, _, obj_ptr, _ = self.predictor._forward_sam_heads(
            backbone_features=backbone_features,
            mask_inputs=self.predictor.mask_downsample(mask_binary.float()),
            high_res_features=[fpn0, fpn1],
        )
        appearing = torch.any(mask_binary.flatten(1).float() > 0.0, dim=1)[..., None].float()
        object_score_logits = 20.0 * appearing - 10.0
        if self.predictor.pred_obj_scores:
            if self.predictor.fixed_no_obj_ptr:
                obj_ptr = appearing * obj_ptr
            obj_ptr = obj_ptr + (1.0 - appearing) * self.predictor.no_obj_ptr
        return high_res_masks, ious, obj_ptr, object_score_logits


def main():
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    predictor = p0.build_predictor("topk").eval()
    device = next(predictor.parameters()).device
    image = torch.from_numpy(np.load(ROOT / "artifacts/phase_c_video/recovered_inputs/F00/image.npy", allow_pickle=False)).to(device)
    mask_logits = torch.from_numpy(np.load(REF / "F00/mask_logits.npy", allow_pickle=False)).float().to(device)
    # add_new_mask reaches _use_mask_as_output as a resized soft mask. Recover
    # that exact input from high_res_masks = mask_input * 20 - 10; do not re-binarize.
    mask = (mask_logits + 10.0) / 20.0
    with torch.inference_mode():
        backbone_out = predictor.forward_image(image)
        _, features, _, sizes = predictor._prepare_backbone_features(backbone_out)
        backbone = features[-1].permute(1, 2, 0).view(-1, predictor.hidden_dim, *sizes[-1]).contiguous()
        high = [x.permute(1, 2, 0).view(x.size(1), x.size(2), *size).contiguous()
                for x, size in zip(features[:-1], sizes[:-1])]
        graph = MaskPromptGraph(predictor).eval()
        expected = list(graph(backbone, high[0], high[1], mask))
    inputs = {"backbone_features": backbone, "fpn0": high[0], "fpn1": high[1], "mask_binary": mask}
    OUT.mkdir(parents=True, exist_ok=True)
    for name, value in inputs.items():
        value.detach().cpu().numpy().tofile(OUT / f"input_{name}.bin")
    pointer_from_next_frame = np.load(REF / "F01/memory.npy", allow_pickle=False)[-4:, 0, :].reshape(-1)
    actual_pointer = expected[NAMES.index("obj_ptr")].detach().cpu().numpy().reshape(-1)
    pointer_row = np_metrics(actual_pointer, pointer_from_next_frame)
    if not pointer_row["pass"]:
        raise RuntimeError(f"Mask-prompt pointer does not match causal reference: {pointer_row}")
    torch.onnx.export(
        graph, tuple(inputs.values()), str(OUT / "model.onnx"),
        input_names=list(inputs), output_names=NAMES, opset_version=17,
        dynamo=False, do_constant_folding=False,
    )
    dropout_nodes_removed = strip_inference_dropout(OUT / "model.onnx")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(OUT / "model.onnx"), sess_options=options,
                                   providers=["CPUExecutionProvider"])
    active = {item.name: inputs[item.name].detach().cpu().numpy() for item in session.get_inputs()}
    got = session.run(NAMES, active)
    checks = []
    for index, (name, actual, expected_value) in enumerate(zip(NAMES, got, expected)):
        reference = expected_value.detach().cpu().numpy()
        reference.tofile(OUT / f"ref_{name}.bin")
        row = np_metrics(actual, reference)
        row["output"] = name
        if not row["pass"]:
            raise RuntimeError(f"ORT mask-prompt mismatch {name}: {row}")
        checks.append(row)
    (OUT / "ref_obj_ptr_from_causal_memory.bin").write_bytes(pointer_from_next_frame.tobytes())
    np.save(REF / "F00/obj_ptr.npy", actual_pointer.reshape(1, 256))
    for name, value in zip(("fpn0", "fpn1", "fpn2"), (high[0], high[1], backbone)):
        np.save(REF / "F00" / f"{name}.npy", value.detach().cpu().numpy())
    write_json(OUT / "manifest.json", {
        "status": "PASS", "graph": "original _use_mask_as_output with real SAM mask-prompt obj_ptr",
        "input_names": list(inputs), "output_names": NAMES,
        "input_shapes": {name: list(value.shape) for name, value in inputs.items()},
        "ort_checks": checks, "pointer_vs_causal_memory": pointer_row,
        "inference_dropout_nodes_removed": dropout_nodes_removed,
        "dropout_nodes_remaining": 0,
        "onnx_sha256": sha256(OUT / "model.onnx"),
        "source_reference_manifest_sha256": sha256(REF / "manifest.json"),
        "first_frame_gt_only": True,
    })
    print("PHASE_C_MASK_PROMPT_EXPORT_PASS", flush=True)


if __name__ == "__main__":
    main()
