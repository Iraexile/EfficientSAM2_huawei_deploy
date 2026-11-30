# P0: original dynamic SMR trace for EfficientSAM2 (PC / RTX 5070 Ti Laptop).
#
# Three configs over the same 18-frame bedroom clip, same box prompt, same weights:
#   full : pristine SAM2 path (golden-equivalent reference, no SMR)
#   topk : original SMR via build_WB_model, --prune_memory --topk_mask, set_drop_ratio=0.95
#   mtp  : original SMR via build_WB_model, --prune_memory only, MTP_theta=0.5
#
# All instrumentation is monkey-patching; vendor sources are not modified.
# Evidence captured per frame / object / attention layer:
#   - mask generation events (policy, kept counts, FIFO stack state)
#   - actual K/V selection events inside WB_RoPEAttention_ca.forward
#     (N_k before vs after boolean indexing = proof selection really happens)
#   - the exact bool masks generated and consumed (npz)
#   - memory-attention inputs/outputs per call (npz, for later window-selection replay)
#   - final video_res_masks per frame (for IoU against the full reference)
#   - provenance: ckpt/frame sha256, params, torch/driver versions

import argparse, hashlib, json, os, sys, time, types
import numpy as np
import torch

torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
REPO = os.path.join(ROOT, "pc", "vendor", "Efficient-SAM2")
CKPT = os.path.join(ROOT, "pc", "checkpoints", "sam2.1_hiera_tiny.pt")
FRAME_DIR = os.path.join(ROOT, "pc", "golden", "video18")
CONFIG_YAML = "configs/sam2.1/sam2.1_hiera_t.yaml"
BOX = np.array([210, 350, 400, 550], dtype=np.float32)  # same prompt as capture_golden18
OBJ_ID = 1

# wandb is only used by the training path of the bypass predictor; stub it out.
_wandb = types.ModuleType("wandb")
_wandb.log = lambda *a, **k: None
sys.modules["wandb"] = _wandb
sys.path.insert(0, REPO)

from sam2.build_sam import build_sam2_video_predictor  # noqa: E402
import sam2.modeling.sam2_base as sb  # noqa: E402


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Tracer:
    def __init__(self, out_dir):
        self.out_dir = out_dir
        self.events = []
        self.cur_frame = None
        self.mask_dir = os.path.join(out_dir, "masks")
        self.ma_dir = os.path.join(out_dir, "ma_io")
        os.makedirs(self.mask_dir, exist_ok=True)
        os.makedirs(self.ma_dir, exist_ok=True)

    def log(self, **kw):
        self.events.append(kw)
        print("TRACE " + json.dumps(kw), flush=True)

    def flush(self):
        with open(os.path.join(self.out_dir, "events.jsonl"), "w", encoding="utf-8") as f:
            for e in self.events:
                f.write(json.dumps(e) + "\n")


def build_predictor(cfg):
    """Build the predictor and (for smr configs) attach the original SMR machinery."""
    predictor = build_sam2_video_predictor(CONFIG_YAML, CKPT, device="cuda")
    predictor.time_log = {}
    for m in (predictor.image_encoder, predictor.memory_attention,
              predictor.memory_encoder, predictor.sam_mask_decoder):
        m.FW_time_log = []

    if cfg == "full":
        predictor.init_memory_info(enable_MeP_info=False)
        predictor.Mem_Frame_Prune = False
        return predictor

    # ---- SMR configs: mirror tools/vos_inference_main.py attribute setup ----
    from build_model.window_bypass import build_WB_model  # noqa: E402

    predictor.memory_temporal_stride_for_eval = 1
    predictor.print_WS = False
    predictor.random_mask = False
    predictor.uniform_mask = False
    predictor.topk_mask = (cfg == "topk")
    predictor.set_drop_ratio = 0.95
    predictor.MTP_theta = 0.5
    predictor.disable_WB = True          # encoder trunk untouched (blocks run original forward)
    predictor.sam2_model = "tiny"
    predictor.win_sel_layer = []
    predictor.fpn_feat_layer = None
    predictor.scale_layer = None
    predictor.Mem_Frame_Prune = False    # no whole-frame deletion; pure token pruning
    predictor.num_frame_to_prune = 0     # -> MTP_id_ed = 4096*6, matches 5*4096 mask
    predictor.WB_theta = 0.6
    predictor.obj_theta = 3.0
    predictor.sel_max_iou = True
    predictor.init_memory_info(enable_MeP_info=True)

    args = types.SimpleNamespace(
        apply_WB=True, prune_memory=True, disable_WB=True, WB_all_layer=False,
        Mem_filter=False, pool_memory=False, pooling_ks=16, small_bypass=False,
        sam2_model="tiny", selected_layers=[], win_sel_layer=[], fpn_feat_layer=None,
    )
    build_WB_model(args, predictor, selected_layers=[])
    assert predictor.prune_memory is True
    for layer in predictor.memory_attention.layers:
        layer.cross_attn_image.drop_ratio_log = []
    return predictor


def install_instrumentation(predictor, tracer, cfg):
    # ---- (1) memory-attention IO recording (all configs) ----
    orig_ma_fwd = predictor.memory_attention.forward

    def rec_ma_fwd(curr, curr_pos=None, memory=None, memory_pos=None, num_obj_ptr_tokens=0):
        out = orig_ma_fwd(curr=curr, curr_pos=curr_pos, memory=memory,
                          memory_pos=memory_pos, num_obj_ptr_tokens=num_obj_ptr_tokens)
        c = curr[0] if isinstance(curr, list) else curr
        cp = curr_pos[0] if isinstance(curr_pos, list) else curr_pos
        mp = memory_pos[0] if isinstance(memory_pos, list) else memory_pos
        f = tracer.cur_frame
        np.savez(os.path.join(tracer.ma_dir, f"ma_f{f:03d}.npz"),
                 curr=c.detach().float().cpu().numpy(),
                 curr_pos=cp.detach().float().cpu().numpy(),
                 memory=memory.detach().float().cpu().numpy(),
                 memory_pos=mp.detach().float().cpu().numpy(),
                 out=out.detach().float().cpu().numpy(),
                 num_obj_ptr_tokens=np.int64(num_obj_ptr_tokens))
        tracer.log(event="ma_call", frame=f, memory_shape=list(memory.shape),
                   num_obj_ptr_tokens=int(num_obj_ptr_tokens))
        return out

    predictor.memory_attention.forward = rec_ma_fwd

    # ---- (2) mask-generation events: wrap SAM2Base.track_step ----
    orig_track_step = sb.SAM2Base.track_step

    def traced_track_step(self, frame_idx, *a, **k):
        tracer.cur_frame = frame_idx
        mi = getattr(self, "mem_info", None)
        pre_last, pre_len = {}, {}
        if mi is not None:
            for o, stack in mi["mem_masks_stack"].items():
                pre_len[o] = len(stack)
                pre_last[o] = stack[-1] if stack else None
        out = orig_track_step(self, frame_idx, *a, **k)
        if mi is not None:
            for o, stack in mi["mem_masks_stack"].items():
                new_entry = stack and (len(stack) > pre_len.get(o, 0)
                                       or stack[-1] is not pre_last.get(o))
                if new_entry:
                    masks = stack[-1]  # list of 4 bool tensors [4096]
                    kept = [int(m.sum()) for m in masks]
                    tracer.log(event="mask_gen", frame=frame_idx, obj=int(o),
                               kept_per_layer=kept, stack_len=len(stack),
                               enable_mem_prune=bool(mi["enable_mem_prune"]))
                    np.savez(os.path.join(
                        tracer.mask_dir, f"gen_f{frame_idx:03d}_o{o}.npz"),
                        **{f"layer{i}": m.detach().cpu().numpy()
                           for i, m in enumerate(masks)})
        return out

    sb.SAM2Base.track_step = traced_track_step

    # ---- (3) actual K/V selection inside WB_RoPEAttention_ca.forward ----
    if cfg != "full":
        for li, layer in enumerate(predictor.memory_attention.layers):
            mod = layer.cross_attn_image
            orig_fwd = mod.forward

            def make_wrapper(mod, orig_fwd, li):
                def wrapper(*a, **k):
                    k_arg = a[1] if len(a) > 1 else k["k"]
                    mi = mod.mem_info
                    o = mi["obj_idx"]
                    N_k = int(k_arg.shape[1])
                    mem_masks = mi["mem_masks"].get(o)
                    active = bool(mi["enable_mem_prune"]) and mem_masks is not None \
                        and len(mem_masks) != 0
                    pre_dl = len(mod.drop_ratio_log)
                    num_excl = a[3] if len(a) > 3 else k.get("num_k_exclude_rope", 0)
                    layer_idx = a[4] if len(a) > 4 else k.get("layer_idx", None)
                    out = orig_fwd(*a, **k)
                    rec = dict(event="ca_forward", frame=tracer.cur_frame, obj=int(o),
                               layer=li, N_k=N_k, num_k_exclude_rope=int(num_excl),
                               prune_active=active)
                    if active:
                        mm = mem_masks[layer_idx]
                        rec["kept"] = int(mm.sum())
                        rec["mask_len"] = int(mm.numel())
                        if len(mod.drop_ratio_log) > pre_dl:
                            dr = float(mod.drop_ratio_log[-1])
                            rec["drop_ratio"] = dr
                            rec["N_k_p"] = int(round(N_k * (1 - dr)))
                        np.save(os.path.join(
                            tracer.mask_dir,
                            f"consume_f{tracer.cur_frame:03d}_o{o}_l{li}.npy"),
                            mm.detach().cpu().numpy())
                    tracer.log(**rec)
                    return out
                return wrapper

            mod.forward = make_wrapper(mod, orig_fwd, li)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", choices=["full", "topk", "mtp"], required=True)
    ap.add_argument("--max_frames", type=int, default=17,
                    help="max_frame_num_to_track (17 = all 18 frames)")
    ap.add_argument("--outdir", required=True)
    args = ap.parse_args()

    t0 = time.time()
    tracer = Tracer(args.outdir)
    predictor = build_predictor(args.config)
    install_instrumentation(predictor, tracer, args.config)

    masks_per_frame = []
    with torch.inference_mode():
        state = predictor.init_state(video_path=FRAME_DIR)
        num_frames = state["num_frames"]
        predictor.add_new_points_or_box(inference_state=state, frame_idx=0,
                                        obj_id=OBJ_ID, box=BOX)
        if args.config == "full":
            gen = predictor.propagate_in_video(state, max_frame_num_to_track=args.max_frames)
        else:
            gen = predictor.propagate_in_video_wj(state, max_frame_num_to_track=args.max_frames)
        for frame_idx, obj_ids, video_res_masks in gen:
            m = (video_res_masks[0, 0] > 0).detach().cpu().numpy()
            masks_per_frame.append(m)
            print(f"frame {frame_idx}: mask_area={int(m.sum())}", flush=True)

    masks_arr = np.stack(masks_per_frame)
    np.savez(os.path.join(args.outdir, "video_res_masks.npz"), masks=masks_arr)

    # ---- provenance / run meta ----
    frame_files = sorted(os.listdir(FRAME_DIR))[:num_frames]
    meta = {
        "config": args.config,
        "policy": {"topk_mask": args.config == "topk", "set_drop_ratio": 0.95,
                   "MTP_theta": 0.5, "random_mask": False, "uniform_mask": False,
                   "Mem_Frame_Prune": False, "num_frame_to_prune": 0,
                   "memory_temporal_stride_for_eval": 1, "disable_WB": True,
                   "selected_layers": []},
        "ckpt": CKPT, "ckpt_sha256": sha256_file(CKPT),
        "frame_dir": FRAME_DIR,
        "frame_sha256": {f: sha256_file(os.path.join(FRAME_DIR, f)) for f in frame_files},
        "box_prompt": BOX.tolist(), "obj_id": OBJ_ID,
        "num_frames_run": len(masks_per_frame),
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "tf32": False, "inference_mode": True,
        "wall_time_s": round(time.time() - t0, 2),
    }
    with open(os.path.join(args.outdir, "run_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    tracer.flush()
    print(f"DONE config={args.config} frames={len(masks_per_frame)} "
          f"events={len(tracer.events)} wall={meta['wall_time_s']}s", flush=True)


if __name__ == "__main__":
    main()
