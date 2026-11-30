# P1: offline same-kernel attention replay.
# Loads per-layer q,k,v captured from the original SMR run, then re-runs the
# original WB_RoPEAttention_ca.forward with (a) the original token mask
# (determinism check vs saved output) and (b) the structured window mask.
# Same module, same weights, same code path -> differences are purely
# algorithmic (the changed key set).
import os, sys, time, json, argparse
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p0_smr_trace as p0
from p1_window_lib import structured_token_mask, theory_bytes

LAYERIO = "pc/structured_memory/p1/layer_io"
OUT = "pc/structured_memory/p1"


def timed_forward(mod, q, k, v, num_excl, li, reps=5):
    torch.cuda.synchronize()
    ts = []
    out = None
    for _ in range(reps):
        t0 = time.perf_counter()
        out = mod.forward(q=q, k=k, v=v, num_k_exclude_rope=num_excl, layer_idx=li)
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1e3)
    return out[0], sorted(ts)[len(ts) // 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--win", type=int, default=8)
    ap.add_argument("--mode", default="anyhit",
                    choices=["anyhit", "threshold", "topk", "hybrid"])
    ap.add_argument("--param", default=None,
                    help="threshold t | topk k | hybrid t,k")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--frames", default="7-17")
    args = ap.parse_args()
    param = None
    if args.param is not None:
        parts = [float(x) for x in args.param.split(",")]
        param = tuple(parts) if len(parts) > 1 else parts[0]
    tag = args.tag or f"w{args.win}_{args.mode}" + (f"_{args.param}" if args.param else "")
    f0, f1 = [int(x) for x in args.frames.split("-")]

    predictor = p0.build_predictor("topk")  # WB classes; masks supplied per replay
    rows = []
    with torch.inference_mode():
        for cfg in ["topk", "mtp"]:
            for li in range(4):
                mod = predictor.memory_attention.layers[li].cross_attn_image
                mod.drop_ratio_log = []
                for f in range(f0, f1 + 1):
                    d = np.load(os.path.join(LAYERIO, cfg, f"layerio_f{f:03d}_l{li}.npz"))
                    q = torch.from_numpy(d["q"]).cuda()
                    k = torch.from_numpy(d["k"]).cuda()
                    v = torch.from_numpy(d["v"]).cuda()
                    out_saved = torch.from_numpy(d["out"]).cuda()
                    num_excl = int(d["num_k_exclude_rope"])
                    orig_mask = torch.from_numpy(d["mem_mask"]).cuda()
                    struct_np, st = structured_token_mask(d["mem_mask"], args.win,
                                                          args.mode, param)
                    struct_mask = torch.from_numpy(struct_np).cuda()

                    masks4 = [orig_mask] * 4
                    mod.mem_info = dict(obj_idx=0, enable_mem_prune=True,
                                        num_maskmem=7, num_frame_to_prune=0,
                                        frame_delete_indices=[],
                                        mem_masks={0: masks4})
                    out_orig, t_orig = timed_forward(mod, q, k, v, num_excl, li)

                    mod.mem_info["mem_masks"] = {0: [struct_mask] * 4}
                    out_struct, t_struct = timed_forward(mod, q, k, v, num_excl, li)

                    det = (out_orig - out_saved).abs().max().item()
                    diff = (out_struct - out_orig)
                    rel = (diff.norm() / out_orig.norm()).item()
                    cos = torch.nn.functional.cosine_similarity(
                        out_orig.flatten(), out_struct.flatten(), dim=0).item()
                    rows.append(dict(cfg=cfg, frame=f, layer=li, w=args.win,
                                     mode=args.mode, param=str(param),
                                     N_k=int(k.shape[1]),
                                     n_orig=int(orig_mask.sum()),
                                     n_struct=int(struct_mask.sum()),
                                     recall=st["recall"], redundancy=st["redundancy"],
                                     det_maxdiff=det, relL2=rel, cos=cos,
                                     t_orig_ms=t_orig, t_struct_ms=t_struct,
                                     kv_bytes_orig=theory_bytes(int(orig_mask.sum())),
                                     kv_bytes_struct=theory_bytes(int(struct_mask.sum()))))
                    print(f"{cfg} f{f} l{li}: det={det:.2e} relL2={rel:.4f} "
                          f"cos={cos:.5f} n_orig={int(orig_mask.sum())} "
                          f"n_struct={int(struct_mask.sum())} "
                          f"t={t_orig:.2f}/{t_struct:.2f}ms", flush=True)

    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"replay_{tag}.json")
    with open(path, "w", encoding="utf-8") as fo:
        json.dump(rows, fo, indent=1)
    # aggregate
    rel = [r["relL2"] for r in rows]
    det = [r["det_maxdiff"] for r in rows]
    print(f"\n[{tag}] n={len(rows)} det_max={max(det):.2e} "
          f"relL2 mean={sum(rel)/len(rel):.4f} max={max(rel):.4f}")
    print("written", path)


if __name__ == "__main__":
    main()
