"""Capture the 72 frozen CAT-00 identities from fresh causal P1 PC runs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
ASSET=Path(os.environ["CAT01_ASSET_ROOT"]).resolve()
PRIVATE=Path(os.environ["CAT01_PRIVATE_ROOT"]).resolve()
sys.path.insert(0,str(REPO))
from pc.structured_memory.v3_practical_u50.src import davis_runtime as dr
sr=sys.modules["sampled_runtime"]
CASES=json.loads((REPO/"pc/structured_memory/cat00/evidence/case_manifest.json").read_text())["cases"]
BY_VIDEO={}
for case in CASES: BY_VIDEO.setdefault(case["sequence"],[]).append(case)
sha=lambda b:hashlib.sha256(b).hexdigest()
def record_file(path):
    return {"bytes":path.stat().st_size,"sha256":sha(path.read_bytes())}
def arr(t):
    return t.detach().float().cpu().contiguous().numpy().copy()
def run_video(sequence,cases):
    targets={(int(c["frame"]),int(c["layer"])):c for c in cases}
    saved={}
    original=sr.sampled_condition_forward
    def capture(module,q,k,v,num_k_exclude_rope,layer_idx,*,method,frame,diagnostic=False,projection_reuse=False):
        key=(int(frame),int(layer_idx))
        if key not in targets or int(module.mem_info["obj_idx"])!=0:
            return original(module,q,k,v,num_k_exclude_rope,layer_idx,method=method,frame=frame,
                            diagnostic=diagnostic,projection_reuse=projection_reuse)
        c=targets[key]; mask=module.mem_info["mem_masks"][0][layer_idx]
        tokens=torch.arange(4096,dtype=torch.long,device=k.device)
        full_k,full_v=sr._pack(k,v,tokens,mask)
        values={"q_pre":arr(q),"k_full_pre":arr(full_k),"v_full_pre":arr(full_v)}
        original_rotate=sr._rotate
        original_attn=sr._attention_output
        def rotated(*args,**kwargs):
            result=original_rotate(*args,**kwargs)
            if "k_full_post" not in values:
                values["k_full_post"]=arr(result[1])
            return result
        def attention(mod,qh,kh,vh):
            output,scores,vheads=original_attn(mod,qh,kh,vh)
            values.update(q_post=arr(qh),k_selected_post=arr(kh),v_selected_post=arr(vh),
                          output_ref=arr(output))
            recent_end=int(kh.shape[-2])-int(num_k_exclude_rope)
            recent_start=recent_end-4096
            values["recent_scores"]=arr(scores[:,:,:,recent_start:recent_end])
            values["recent_v"]=arr(vh[:,:,recent_start:recent_end,:])
            return output,scores,vheads
        sr._rotate=rotated; sr._attention_output=attention
        try:
            result=original(module,q,k,v,num_k_exclude_rope,layer_idx,method=method,frame=frame,
                            diagnostic=diagnostic,projection_reuse=projection_reuse)
        finally:
            sr._rotate=original_rotate; sr._attention_output=original_attn
        output,recent,selection,costs,rows=result
        values["v_full_post"]=arr(module._separate_heads(module.v_proj(full_v),module.num_heads))
        values["out_proj_weight"]=arr(module.out_proj.weight)
        values["out_proj_bias"]=arr(module.out_proj.bias)
        assert projection_reuse and method=="S64" and len(selection["block_ids"])==128
        target=PRIVATE/"cases"/c["case_id"]
        target.mkdir(parents=True,exist_ok=True)
        file=target/"replay.npz"
        np.savez_compressed(file,**values)
        actual=[int(i) for i in selection["block_ids"]]
        meta={
            "case_id":c["case_id"],"sequence":sequence,"frame":frame,"object_id":1,"layer":layer_idx,
            "source_path":"U50-S64-P1 PC causal","precision":"FP32 compute; BF16 memory bank",
            "original_dtypes":{"q":str(q.dtype),"k":str(k.dtype),"v":str(v.dtype)},
            "block_ids":actual,"cat00_p0_ids_equal":actual==c["block_ids"],
            "cat00_p0_ids_sha256":c["block_ids_sha256"],
            "full_nk":int(full_k.shape[1]),"selected_nk":int(values["k_selected_post"].shape[-2]),
            "num_obj_ptr_tokens":int(num_k_exclude_rope),"smr_history_count":int(mask.sum()),
            "smr_mask_sha256":sha(mask.detach().cpu().numpy().tobytes()),
            "q_scale":256**-0.5,"softmax_axis":"all selected condition and other Memory",
            "recent_score_start":int(values["k_selected_post"].shape[-2])-int(num_k_exclude_rope)-4096,
            "shape_dtype":{name:{"shape":list(a.shape),"dtype":str(a.dtype)} for name,a in values.items()},
            "replay_file":f"private://cases/{c['case_id']}/replay.npz","replay_file_record":record_file(file),
        }
        (target/"meta.json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf-8")
        saved[c["case_id"]]=meta
        print(f"CAPTURE {c['case_id']} size={meta['replay_file_record']['bytes']}",flush=True)
        return result
    sr.sampled_condition_forward=capture
    try:
        last=max(int(c["frame"]) for c in cases)
        result=dr.run_video(config_id="U50-S64-P1",subset="val",sequence=sequence,
                            davis_root=ASSET/"pc/outputs/davis2017/DAVIS",
                            prediction_root=PRIVATE/"predictions",
                            max_frame_num_to_track=last)
    finally:
        sr.sampled_condition_forward=original
    assert len(saved)==len(cases) and result["condition_memory_unmodified"]
    return saved,result
def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--sequences"); args=parser.parse_args()
    names=args.sequences.split(",") if args.sequences else list(BY_VIDEO)
    metadata=[]
    for seq in names:
        started=time.time(); saved,result=run_video(seq,BY_VIDEO[seq])
        metadata.extend(saved.values())
        print(f"VIDEO PASS {seq} cases={len(saved)} frames={len(result['frame_names'])} s={time.time()-started:.1f}",flush=True)
        torch.cuda.empty_cache()
    manifest={"status":"PASS","case_count":len(metadata),"cases":metadata,
              "source_commit":"ef3b0755dd73475fe58a8f9646f7cbaa2aaedf7a",
              "checkpoint_sha256":sha((ASSET/"pc/checkpoints/sam2.1_hiera_tiny.pt").read_bytes()),
              "cat00_manifest_sha256":sha((REPO/"pc/structured_memory/cat00/evidence/case_manifest.json").read_bytes()),
              "source_sha256":{str(p.relative_to(REPO)):sha(p.read_bytes()) for p in (
                  REPO/"pc/structured_memory/v3_practical_u50/src/davis_runtime.py",
                  REPO/"pc/structured_memory/v3_practical_u50/src/sampled_runtime.py",
                  REPO/"pc/structured_memory/v3_practical_u50/src/sampled_o1.py",
                  REPO/"pc/structured_memory/p0_smr_trace.py")},
              "torch":torch.__version__,"gpu":torch.cuda.get_device_name(0),
              "tf32_matmul":torch.backends.cuda.matmul.allow_tf32}
    path=HERE/"private"/("capture_manifest_"+("_".join(names))+".json")
    path.parent.mkdir(exist_ok=True); path.write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"status":"PASS","cases":len(metadata),"p0_ids_equal":sum(c["cat00_p0_ids_equal"] for c in metadata)}),flush=True)
if __name__=="__main__":main()
