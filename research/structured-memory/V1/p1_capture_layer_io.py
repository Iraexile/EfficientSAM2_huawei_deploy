# P1: capture per-layer cross-attention inputs/outputs (q,k,v,out) during pruned
# frames of the original SMR run, for offline same-kernel attention replay.
# Runs the full 18-frame propagation with the same setup as P0 (deterministic),
# saves to pc/structured_memory/p1/layer_io/{topk,mtp}/.
import os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p0_smr_trace as p0  # sets torch flags, sys.path, wandb stub

OUT_ROOT = "pc/structured_memory/p1/layer_io"


def run(cfg):
    out_dir = os.path.join(OUT_ROOT, cfg)
    os.makedirs(out_dir, exist_ok=True)
    predictor = p0.build_predictor(cfg)

    cur = {"frame": None}
    import sam2.modeling.sam2_base as sb
    orig_track_step = sb.SAM2Base.track_step

    def set_frame(self, frame_idx, *a, **k):
        cur["frame"] = frame_idx
        return orig_track_step(self, frame_idx, *a, **k)
    sb.SAM2Base.track_step = set_frame

    for li, layer in enumerate(predictor.memory_attention.layers):
        mod = layer.cross_attn_image
        mod.drop_ratio_log = []
        orig_fwd = mod.forward

        def make_wrapper(mod, orig_fwd, li):
            def wrapper(*a, **k):
                mi = mod.mem_info
                o = mi["obj_idx"]
                mem_masks = mi["mem_masks"].get(o)
                active = bool(mi["enable_mem_prune"]) and mem_masks is not None \
                    and len(mem_masks) != 0
                out = orig_fwd(*a, **k)
                if active:
                    q = a[0] if len(a) > 0 else k["q"]
                    kk = a[1] if len(a) > 1 else k["k"]
                    v = a[2] if len(a) > 2 else k["v"]
                    num_excl = a[3] if len(a) > 3 else k.get("num_k_exclude_rope", 0)
                    f = cur["frame"]
                    np.savez(os.path.join(out_dir, f"layerio_f{f:03d}_l{li}.npz"),
                             q=q.detach().float().cpu().numpy(),
                             k=kk.detach().float().cpu().numpy(),
                             v=v.detach().float().cpu().numpy(),
                             out=out[0].detach().float().cpu().numpy(),
                             num_k_exclude_rope=np.int64(num_excl),
                             mem_mask=mem_masks[li].detach().cpu().numpy())
                    print(f"saved layer io f{f} l{li}", flush=True)
                return out
            return wrapper

        mod.forward = make_wrapper(mod, orig_fwd, li)

    with torch.inference_mode():
        state = predictor.init_state(video_path=p0.FRAME_DIR)
        predictor.add_new_points_or_box(inference_state=state, frame_idx=0,
                                        obj_id=p0.OBJ_ID, box=p0.BOX)
        n = 0
        for _ in predictor.propagate_in_video_wj(state, max_frame_num_to_track=17):
            n += 1
    print(f"{cfg}: propagated {n} frames", flush=True)


if __name__ == "__main__":
    for cfg in ["topk", "mtp"]:
        t0 = time.time()
        run(cfg)
        print(f"{cfg} done in {time.time()-t0:.1f}s", flush=True)
