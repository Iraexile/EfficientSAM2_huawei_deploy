"""Read-only intermediate tracing for the actual WB MemoryAttention path."""
from __future__ import annotations


def install_detailed_memory_trace(predictor, frame_state: dict, active_frames: set[int], sink: dict):
    """Reproduce WB layer operations exactly and retain detached CPU tensors."""
    originals = []
    for layer_id, layer in enumerate(predictor.memory_attention.layers):
        original = layer.forward
        originals.append((layer, original))

        def make_traced(mod, original_forward, li):
            def traced_forward(
                tgt, memory, pos=None, query_pos=None, num_k_exclude_rope=0, layer_idx=None,
            ):
                frame = int(frame_state["frame"])
                enabled = frame in active_frames
                layer_input = tgt
                self_residual = mod._forward_sa(tgt, query_pos)
                self_delta = self_residual - tgt
                ca_normalized = mod.norm2(self_residual)
                ca_query = ca_normalized + query_pos if mod.pos_enc_at_cross_attn_queries else ca_normalized
                ca_key = memory + pos if mod.pos_enc_at_cross_attn_keys else memory
                ca_output, _ = mod.cross_attn_image(
                    q=ca_query, k=ca_key, v=memory,
                    num_k_exclude_rope=num_k_exclude_rope, layer_idx=layer_idx,
                )
                residual_output = self_residual + mod.dropout2(ca_output)
                ffn_normalized = mod.norm3(residual_output)
                ffn_delta = mod.linear2(mod.dropout(mod.activation(mod.linear1(ffn_normalized))))
                layer_output = residual_output + mod.dropout3(ffn_delta)
                if enabled:
                    sink[(frame, li)] = {
                        "layer_input": layer_input,
                        "self_delta": self_delta,
                        "self_residual": self_residual,
                        "ca_query": ca_query,
                        "ca_output": ca_output,
                        "residual_output": residual_output,
                        "ffn_delta": ffn_delta,
                        "layer_output": layer_output,
                    }
                    sink[(frame, li)] = {
                        key: value.detach().float().cpu().numpy().copy()
                        for key, value in sink[(frame, li)].items()
                    }
                return layer_output
            return traced_forward

        layer.forward = make_traced(layer, original, layer_id)

    def restore():
        for layer, original in originals:
            layer.forward = original

    return restore


def install_reference_hooks(predictor, frame_state: dict, active_frames: set[int], sink: dict):
    """Capture common intermediates without replacing ordinary forward operations."""
    handles = []

    def active():
        return int(frame_state["frame"]) in active_frames

    for layer_id, layer in enumerate(predictor.memory_attention.layers):
        def layer_hook(module, args, kwargs, output, li=layer_id):
            if active():
                tgt = kwargs["tgt"] if "tgt" in kwargs else args[0]
                sink[(int(frame_state["frame"]), li, "layer_input")] = tgt.detach().float().cpu().numpy().copy()
                sink[(int(frame_state["frame"]), li, "layer_output")] = output.detach().float().cpu().numpy().copy()

        def ca_hook(module, args, output, li=layer_id):
            if active():
                sink[(int(frame_state["frame"]), li, "ca_output")] = output[0].detach().float().cpu().numpy().copy()

        handles.append(layer.register_forward_hook(layer_hook, with_kwargs=True))
        handles.append(layer.cross_attn_image.register_forward_hook(ca_hook))

    def final_hook(module, args, output):
        if active():
            sink[(int(frame_state["frame"]), -1, "memory_attention_output")] = output.detach().float().cpu().numpy().copy()

    handles.append(predictor.memory_attention.register_forward_hook(final_hook))

    def restore():
        for handle in handles:
            handle.remove()

    return restore


def install_final_hook(predictor, frame_state: dict, active_frames: set[int], sink: dict):
    handles = []

    def final_hook(module, args, output):
        frame = int(frame_state["frame"])
        if frame in active_frames:
            sink[frame] = output.detach().float().cpu().numpy().copy()

    handles.append(predictor.memory_attention.register_forward_hook(final_hook))

    def restore():
        for handle in handles:
            handle.remove()

    return restore
