"""Video-only serial graph outputs: final MA, online IDs and original SMR Top-204."""
from __future__ import annotations

import torch
from torch import nn

from phase_c_graph import make_phase_c_graph
from replay_graph import DIAGNOSTIC_OUTPUTS
from phase_c_graph import PHASE_C_DIAGNOSTIC_OUTPUTS

VIDEO_OUTPUT_NAMES = {
    "C0": ["output"] + [f"smr_token_ids{layer}" for layer in range(4)],
    "C2": ["output"] + [f"block_ids{layer}" for layer in range(4)] + [f"smr_token_ids{layer}" for layer in range(4)],
}


def canonical_ascending(ids: torch.Tensor) -> torch.Tensor:
    """Ascending unique IDs without backend Sort/ascending-TopK ambiguity."""
    count = ids.numel()
    ranks = (ids.unsqueeze(0) < ids.unsqueeze(1)).sum(dim=1)
    one_hot = torch.nn.functional.one_hot(ranks, count).to(ids.dtype)
    return (one_hot * ids.unsqueeze(1)).sum(dim=0)


def video_output_names(mode: str, smr_fifo_update: bool, include_smr_mass: bool = False,
                       include_block_scores: bool = False) -> list[str]:
    names = VIDEO_OUTPUT_NAMES[mode]
    names = names if smr_fifo_update else (["output"] + [f"block_ids{layer}" for layer in range(4)] if mode == "C2" else ["output"])
    if include_smr_mass and smr_fifo_update:
        names = names + [f"smr_mass{layer}" for layer in range(4)]
    if include_block_scores and mode == "C2":
        names = names + [f"block_scores{layer}" for layer in range(4)]
    return names


class PhaseCVideoGraph(nn.Module):
    def __init__(self, memory_attention, mode, history_masks, num_obj_ptr_tokens,
                 smr_fifo_update=True, include_smr_mass=False, include_block_scores=False):
        super().__init__()
        if mode not in VIDEO_OUTPUT_NAMES:
            raise ValueError(mode)
        self.mode = mode
        self.smr_fifo_update = bool(smr_fifo_update)
        self.include_smr_mass = bool(include_smr_mass)
        self.include_block_scores = bool(include_block_scores)
        self.graph = make_phase_c_graph(
            memory_attention, mode, history_masks, num_obj_ptr_tokens,
            diagnostic=True, variable_memory_layout=(mode == "C0"),
        )

    def forward(self, *inputs):
        values = self.graph(*inputs)
        names = DIAGNOSTIC_OUTPUTS if self.mode == "C0" else PHASE_C_DIAGNOSTIC_OUTPUTS
        outputs = {name: value for name, value in zip(names, values)}
        result = [outputs["output"]]
        if self.mode == "C2":
            result.extend(outputs[f"block_ids{layer}"] for layer in range(4))
        if not self.smr_fifo_update:
            if self.include_block_scores and self.mode == "C2":
                result.extend(outputs[f"block_scores{layer}"] for layer in range(4))
            return tuple(result)
        masses = []
        for layer in range(4):
            # Exact original SMR: softmax over the 4096 recent-frame keys,
            # mean over 4096 Queries, then Top-204 for this layer's FIFO entry.
            mass = torch.softmax(outputs[f"recent_scores{layer}"], dim=-1).mean(dim=0)
            masses.append(mass)
            ids = torch.topk(mass, 204, largest=True, sorted=True).indices
            result.append(canonical_ascending(ids))
        if self.include_smr_mass:
            result.extend(masses)
        if self.include_block_scores and self.mode == "C2":
            result.extend(outputs[f"block_scores{layer}"] for layer in range(4))
        return tuple(result)
