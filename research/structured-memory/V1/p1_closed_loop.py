# P1-C: closed-loop Structured Window SMR on the real 18-frame PC inference path.
# Same weights / prompt / input as P0. The consumed token-level mask inside
# WB_RoPEAttention_ca.forward is replaced by its structured window expansion
# (monkey-patch only; vendor untouched). Records per-frame masks, timing,
# selection overhead, token counts, and post-hoc IoU vs the P0 references.
import os, sys, time, json, argparse
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p0_smr_trace as p0
from p1_window_lib import structured_token_mask, theory_bytes

OUT_ROOT = "pc/structured_memory/p1/closed"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--win", type=int, required=True)
    ap.add_argument("--mode", required=True,
                    choices=["anyhit", "threshold", "topk", "hybrid"])
    ap.add_argument("--param", default=None)
    ap.add_argument("--masksrc", required=True, choices=["topk", "mtp"])
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    param = None
    if args.param is not None:
        parts = [float(x) for x in args.param.split(",")]
        param = tuple(parts) if len(parts) > 1 else parts[0]

    out_dir = os.path.join(OUT_ROOT, args.tag)
    os.makedirs(out_dir, exist_ok=True)
    predictor = p0.build_predictor(args.masksrc)

    cur = {"frame": None}
    import sam2.modeling.sam2_base as sb
    orig_track_step = sb.SAM2Base.track_step

    def set_frame(self, frame_idx, *a, **k):
        cur["frame"] = frame_idx
        return orig_track_step(self, frame_idx, *a, **k)
    sb.SAM2Base.track_step = set_frame

    events = []
    sel_time_total = 0.0

    for li, layer in enumerate(predictor.memory_attention.layers):
        mod = layer.cross_attn_image
        mod.drop_ratio_log = []
        orig_fwd = mod.forward

        def make_wrapper(mod, orig_fwd, li):
            def wrapper(*a, **k):
                nonlocal sel_time_total
                mi = mod.mem_info
                o = mi["obj_idx"]
                mem_masks = mi["mem_masks"].get(o)
                active = bool(mi["enable_mem_prune"]) and mem_masks is not None \
                    and len(mem_masks) != 0
                if not active:
                    return orig_fwd(*a, **k)
                orig_mask = mem_masks[li]
                t0 = time.perf_counter()
                struct_np, st = structured_token_mask(orig_mask.cpu().numpy(),
                                                      args.win, args.mode, param)
                struct = torch.from_numpy(struct_np).to(orig_mask.device)
                sel_time_total += time.perf_counter() - t0
                mem_masks[li] = struct
                try:
                    out = orig_fwd(*a, **k)
                finally:
                    mem_masks[li] = orig_mask
                if li == 0:
                    events.append(dict(event="struct_select", frame=cur["frame"],
                                       n_orig=int(orig_mask.sum()),
                                       n_struct=int(struct.sum()),
                                       recall=st["recall"],
                                       redundancy=st["redundancy"]))
                return out
            return wrapper

        mod.forward = make_wrapper(mod, orig_fwd, li)

    masks_per_frame, frame_times = [], []
    t_start = time.time()
    with torch.inference_mode():
        state = predictor.init_state(video_path=p0.FRAME_DIR)
        predictor.add_new_points_or_box(inference_state=state, frame_idx=0,
                                        obj_id=p0.OBJ_ID, box=p0.BOX)
        for frame_idx, obj_ids, video_res_masks in predictor.propagate_in_video_wj(
                state, max_frame_num_to_track=17):
            tf = time.time()
            masks_per_frame.append((video_res_masks[0, 0] > 0).cpu().numpy())
            frame_times.append(tf - t_start)
            t_start = tf
            print(f"frame {frame_idx} area={int(masks_per_frame[-1].sum())} "
                  f"t={frame_times[-1]*1e3:.1f}ms", flush=True)

    masks_arr = np.stack(masks_per_frame)
    np.savez(os.path.join(out_dir, "video_res_masks.npz"), masks=masks_arr)

    # IoU vs P0 references
    refs = {}
    for ref in ["full", "topk", "mtp"]:
        refs[ref] = np.load(f"pc/structured_memory/p0/{ref}/video_res_masks.npz")["masks"]
    iou = {}
    for ref, rm in refs.items():
        per = []
        for f in range(len(masks_arr)):
            i = (masks_arr[f] & rm[f]).sum()
            u = (masks_arr[f] | rm[f]).sum()
            per.append(float(i / u))
        iou[ref] = per

    summary = dict(
        tag=args.tag, win=args.win, mode=args.mode, param=args.param,
        masksrc=args.masksrc,
        sel_time_total_ms=sel_time_total * 1e3,
        frame_times_ms=[round(t * 1e3, 2) for t in frame_times],
        iou_vs={k: dict(min=min(v), mean=sum(v) / len(v), per_frame=v)
                for k, v in iou.items()},
        events=events,
    )
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as fo:
        json.dump(summary, fo, indent=1)
    print(f"\n[{args.tag}] sel_overhead_total={sel_time_total*1e3:.1f}ms")
    for ref in refs:
        print(f"  IoU vs {ref}: min={min(iou[ref]):.4f} "
              f"mean={sum(iou[ref])/len(iou[ref]):.4f}")
    print("written", out_dir)


if __name__ == "__main__":
    main()
