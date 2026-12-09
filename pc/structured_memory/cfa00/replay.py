"""CFA-00: serial four-layer P1 replay on authenticated local captures."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

VIDEOS = ("dog", "bike-packing", "drift-straight", "kite-surf", "goat", "soapbox")
FRAMES = (7, 8, 17)
GATES = 1e-4
N = 4096
RECENT = 4096
SCALE = 1 / 16
TIMED = (("dog", 7), ("drift-straight", 7), ("soapbox", 7))

def sha(path):
    return hashlib.file_digest(path.open("rb"), "sha256").hexdigest()

def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")

def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

def differences(a, b):
    err = (a - b).abs()
    return {"bitwise": torch.equal(a.contiguous().view(torch.int32), b.contiguous().view(torch.int32)),
            "max_abs": err.max().item(),
            "nonfinite": int((~torch.isfinite(a)).sum()),
            "pass": torch.allclose(a, b, atol=GATES, rtol=GATES)}

def rotate(x, cs):
    cos, sin = cs
    a, b = x.reshape(*x.shape[:-1], -1, 2).unbind(-1)
    return torch.stack((a*cos-b*sin, a*sin+b*cos), dim=-1).flatten(-2)

def heads(proj, x):
    return proj(x).unsqueeze(1)

def attention(q, k, v, mode, pointers=None):
    if mode == "sdpa":
        return F.scaled_dot_product_attention(q, k, v, dropout_p=0), None
    end = k.shape[-2] - (pointers or 0)
    if mode == "dense":
        logits = (q @ k.transpose(-1,-2)) * SCALE
        recent = None if pointers is None else logits[0,0,:,end-RECENT:end]
        return torch.softmax(logits, dim=-1) @ v, recent
    tile = 512
    output = q.new_empty(q.shape)
    recent = None if pointers is None else q.new_empty((q.shape[-2], RECENT))
    end = k.shape[-2] - (pointers or 0)
    for lo in range(0, q.shape[-2], tile):
        sl = slice(lo, lo+tile)
        logits = (q[:, :, sl] @ k.transpose(-1,-2)) * SCALE
        output[:, :, sl] = torch.softmax(logits, dim=-1) @ v
        if recent is not None:
            recent[sl] = logits[0, 0, :, end-RECENT:end]
    return output, recent

def smr(scores):
    return torch.topk(torch.softmax(scores, dim=-1).mean(dim=0), 204).indices

class Replay:
    def __init__(self, workspace):
        practical = workspace/"pc/structured_memory/v3_practical_u50"
        for path in (workspace, practical/"src", practical.parent, workspace/"pc/vendor/Efficient-SAM2"):
            sys.path.insert(0, str(path))
        import davis_runtime as dr
        from sampled_o1 import attention_mass_scores, select_block_ids
        from v3_layer_sensitivity.src.block_selection import indices_from_blocks
        from sam2.modeling.position_encoding import compute_axial_cis
        self.mass, self.select, self.indices = attention_mass_scores, select_block_ids, indices_from_blocks
        predictor = dr.p0.build_sam2_video_predictor(dr.p0.CONFIG_YAML, dr.p0.CKPT, device="cpu")
        self.ma = predictor.memory_attention.eval()
        self.freq = torch.view_as_real(compute_axial_cis(dim=256, end_x=64, end_y=64, theta=10000.0))
        self.cs = self.freq.unbind(-1)

    def run(self, x, modes=("dense","dense"), inspect=False):
        curr = x["curr"]
        pos = x["curr_pos"].transpose(0,1)
        state = curr.transpose(0,1)
        if self.ma.pos_enc_at_input:
            state = state + .1*pos
        memory = x["memory"].transpose(0,1)
        mem_pos = x["memory_pos"].transpose(0,1)
        pointers = memory.shape[1]-28672
        assert pointers >= 0 and state.shape == (1,4096,256)
        details = []
        feedback = []
        for layer, base in enumerate(self.ma.layers):
            module = base.self_attn
            assert module.num_heads == 1
            norm = base.norm1(state)
            qk = norm + pos if base.pos_enc_at_attn else norm
            q = rotate(heads(module.q_proj,qk), self.cs)
            k = rotate(heads(module.k_proj,qk), self.cs)
            v = heads(module.v_proj,norm)
            attn, _ = attention(q,k,v,modes[0])
            update = module.out_proj(attn[:,0])
            before = state
            state = state + base.dropout1(update)
            self_info = (q,k,v,update,before) if inspect else None

            module = base.cross_attn_image
            assert module.num_heads == 1
            norm = base.norm2(state)
            q_input = norm + pos if base.pos_enc_at_cross_attn_queries else norm
            cq = rotate(heads(module.q_proj,q_input), self.cs)
            history = x[f"history_mask{layer}"].bool()
            positions = torch.cat((torch.arange(N), torch.where(history)[0]+N,
                                   torch.arange(24576, memory.shape[1])))
            kv_input = memory + mem_pos if base.pos_enc_at_cross_attn_keys else memory
            ck = heads(module.k_proj,kv_input.index_select(1,positions))
            rope_end = ck.shape[-2]-pointers
            freq = self.freq.index_select(0,positions[:rope_end] % N)
            ck = torch.cat((rotate(ck[:,:,:rope_end],freq.unbind(-1)),ck[:,:,rope_end:]),dim=2)
            block = self.select(self.mass(cq,ck,method="S64").block_scores,128)
            keep = torch.cat((torch.from_numpy(self.indices(block)),torch.arange(N,ck.shape[-2])))
            ck = ck.index_select(2,keep)
            cv = heads(module.v_proj,memory.index_select(1,positions.index_select(0,keep)))
            ca, recent = attention(cq,ck,cv,modes[1],pointers)
            cross = module.out_proj(ca[:,0])
            feedback.append(recent)
            if inspect:
                details.append(dict(self_data=self_info,cross_data=(cq,ck,cv,cross,state),
                                    cross=cross,recent=recent,block=block,smr=smr(recent),
                                    recent_v=cv[:,:,cv.shape[-2]-pointers-N:cv.shape[-2]-pointers]))
            state = state + base.dropout2(cross)
            ff = base.linear2(base.dropout(base.activation(base.linear1(base.norm3(state)))))
            state = state + base.dropout3(ff)
        return self.ma.norm(state).transpose(0,1), details if inspect else feedback

def load_case(root, video, frame):
    folder = root/video
    evidence = folder/"capture_manifest.json"
    manifest = json.loads(evidence.read_text(encoding="utf-8-sig"))
    assert manifest["status"]=="PASS" and manifest["sequence"]==video
    assert manifest["object_id"]==1 and manifest["config_id"]=="U50-S64-P1"
    assert frame in manifest["online_frames"] and manifest["condition_memory_unmodified"]
    base = f"F{frame:02d}/"
    names = ["curr","curr_pos","memory","memory_pos","reference_ma_output"]
    names += [f"{name}{layer}" for layer in range(4) for name in ("history_mask","reference_cross_output_l")]
    sources = {item["path"]: item for item in manifest["source_files"]}
    files = []
    data = {}
    for name in names:
        path = base + name + ".npy"
        item = sources[path]
        source = folder/path
        assert source.stat().st_size==item["bytes"] and sha(source)==item["sha256"], path
        array = np.load(source,allow_pickle=False)
        assert np.isfinite(array).all(), path
        data[name] = torch.from_numpy(array)
        files.append(dict(path=path, sha256=item["sha256"],bytes=item["bytes"],shape=list(array.shape),dtype=str(array.dtype)))
    event_path = folder/"selection_events.json"
    data["captured"] = json.loads(event_path.read_text(encoding="utf-8-sig"))
    return data, dict(video=video,frame=frame,object_id=1,config=manifest["config_id"],
                      source_schema=manifest["schema"],source_hashes=manifest["source_sha256"],
                      manifest_sha256=sha(evidence),selection_events_sha256=sha(event_path),files=files)

def cosine(a,b):
    return F.cosine_similarity(a,b,dim=-1)

def qtiles(idx):
    row,col = idx//64,idx%64
    near=row*64+(col^1)
    far=((row+31)%64)*64+(col+29)%64
    return near,far

def relrows(a,b):
    return (a-b).norm(dim=-1)/a.norm(dim=-1).clamp_min(1e-8)

def stats(values):
    return [float(x) for x in np.quantile(values.detach().numpy(),[.05,.5,.95,.99])]

def diagnostics(tensors, idx, kind):
    query,key,value,update,before = tensors
    q,k,v = query[0,0],key[0,0],value[0,0]
    u = update[0]
    near, far = qtiles(idx)
    pq, pn, pf = [torch.softmax(q[ids]@k.T*SCALE,dim=-1) for ids in (idx,near,far)]
    qe, ue = cosine(q[idx],q[near]), relrows(u[idx],u[near])
    energy = torch.linalg.eigvalsh(pq.double() @ pq.double().T).clamp_min(0)
    penergy = energy / energy.sum()
    q_energy = torch.linalg.eigvalsh(q[idx].double() @ q[idx].double().T).clamp_min(0)
    q_energy /= q_energy.sum()
    small = int(torch.unique(q,dim=0).shape[0])
    residual = u[idx].norm(dim=-1)/before[0,idx].norm(dim=-1).clamp_min(1e-8)
    metrics = dict(q_local=stats(qe),q_nonlocal=stats(cosine(q[idx],q[far])),
                   attn_local=stats(cosine(pq,pn)),attn_nonlocal=stats(cosine(pq,pf)),
                   update_relative_local=stats(ue),update_relative_nonlocal=stats(relrows(u[idx],u[far])),
                   update_over_residual=stats(residual),
                   q_cos_vs_local_update_error=float(np.corrcoef(qe.numpy(),ue.numpy())[0,1]),
                   sampled_q_top16_energy=float(q_energy[-16:].sum()),
                   sampled_attention_top16_energy=float(penergy[-16:].sum()),
                   sampled_attention_participation_rank=float(1/penergy.square().sum()), unique_q=small)
    counter = [{"token":int(idx[i]),"other_token":int(near[i]),"q_cosine":float(qe[i]),
                "update_rel_l2":float(ue[i]),"attention_cosine":float(cosine(pq[i],pn[i])),
                "update_over_residual":float(residual[i])}
               for i in torch.argsort(ue * (qe>.90),descending=True)[:3] if qe[i]>.90]
    if kind=="self":
        ids=torch.arange(N)
        local=((idx[:,None]//64-ids//64).abs()<=4)&((idx[:,None]%64-ids%64).abs()<=4)
        weight=pq*local
        retained=weight.sum(-1)
        restricted=(weight/retained[:,None].clamp_min(1e-30))@v
        err=relrows(pq@v,restricted)
        metrics.update(local_radius4_mass=stats(retained),local_radius4_preprojection_error=stats(err))
        for i in torch.argsort(err,descending=True)[:3]:
            counter.append(dict(token=int(idx[i]),retained_mass=float(retained[i]),local_update_rel_l2=float(err[i])))
    return metrics,counter

def temporal(current,previous,idx):
    q,u=current[0][0,0],current[3][0]
    p,v=previous[0][0,0],previous[3][0]
    row,col=idx//64,idx%64
    ids=torch.stack([(row+dy).clamp(0,63)*64+(col+dx).clamp(0,63)
                     for dy in range(-2,3) for dx in range(-2,3)],dim=1)
    sims=cosine(q[idx,None],p[ids])
    j=sims.argmax(dim=1)
    match=ids[torch.arange(idx.numel()),j]
    return dict(same_q_cos=stats(cosine(q[idx],p[idx])),
                best_local_q_cos=stats(sims.max(dim=1).values),
                same_update_rel=stats(relrows(u[idx],v[idx])),
                best_local_update_rel=stats(relrows(u[idx],v[match])))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--workspace",required=True,type=Path)
    p.add_argument("--kvr01",required=True,type=Path)
    p.add_argument("--kvr011",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(20261209)
    idx=torch.randperm(N)[:128]
    replay=Replay(args.workspace)
    manifests=[]; layer_rows=[]; temporal_rows=[]; checks=[]; timers=[]
    for video in VIDEOS:
        root=args.kvr01 if video in ("bike-packing","drift-straight") else args.kvr011
        prior=None
        for frame in FRAMES:
            data,manifest=load_case(root,video,frame)
            provenance=manifest["source_hashes"]
            for key,path in (("adapter","v3_practical_u50/src/davis_runtime.py"),
                             ("sampled_runtime","v3_practical_u50/src/sampled_runtime.py"),
                             ("sampled_o1","v3_practical_u50/src/sampled_o1.py")):
                assert sha(args.workspace/"pc/structured_memory"/path)==provenance[key]
            assert sha(args.workspace/"pc/checkpoints/sam2.1_hiera_tiny.pt")==provenance["checkpoint"]
            manifests.append(manifest)
            dense, ref=replay.run(data,inspect=True)
            capture=data["reference_ma_output"].reshape_as(dense)
            capture_check=differences(dense,capture)
            captured=data["captured"]
            if isinstance(captured,dict):
                captured=captured["events"]
            event_count=0
            for layer, d in enumerate(ref):
                cross_ref=data[f"reference_cross_output_l{layer}"].reshape_as(d["cross"])
                matches=[e for e in captured if int(e["frame"])==frame and int(e["object_id"])==1 and int(e["layer"])==layer]
                assert len(matches)==1
                capture_ids=np.array_equal(d["block"],matches[0]["block_ids"])
                event_count+=int(capture_ids)
                for name in ("self","cross"):
                    metric,counter=diagnostics(d[name+"_data"],idx,name)
                    layer_rows.append(dict(video=video,frame=frame,layer=layer,path=name,
                                           metrics=metric,counterexamples=counter))
                    if frame==8:
                        temporal_rows.append(dict(video=video,from_frame=7,to_frame=8,layer=layer,path=name,
                            metrics=temporal(d[name+"_data"],prior[layer][name],idx)))
                checks.append(dict(video=video,frame=frame,layer=layer,mode="capture",
                                   ma=capture_check,cross=differences(d["cross"],cross_ref),block_equal=capture_ids))
            if frame==7:
                prior=[{name:(d[name+"_data"][0],None,None,d[name+"_data"][3]) for name in ("self","cross")}
                       for d in ref]
            for name, modes in (("self_sdpa",("sdpa","dense")),("cross_tile",("dense","tile"))):
                if (video,frame) not in TIMED:
                    continue
                new, details=replay.run(data,modes,inspect=True)
                passed=True
                for layer,(a,b) in enumerate(zip(details,ref)):
                    row=dict(video=video,frame=frame,layer=layer,mode=name,ma=differences(new,dense),
                             self_update=differences(a["self_data"][3],b["self_data"][3]),
                             cross=differences(a["cross"],b["cross"]),
                             recent=differences(a["recent"],b["recent"]),
                             recent_v=differences(a["recent_v"],b["recent_v"]),
                             block_equal=np.array_equal(a["block"],b["block"]),
                             smr_order=torch.equal(a["smr"],b["smr"]),
                             smr_set=torch.equal(a["smr"].sort().values,b["smr"].sort().values))
                    checks.append(row)
                    passed &= all(row[key]["pass"] for key in ("ma","self_update","cross","recent","recent_v"))
                    passed &= all(row[key] for key in ("block_equal","smr_order","smr_set"))
                del new,details,a,b
                if passed and capture_check["pass"] and event_count==4:
                    for variant in (("dense","dense"),modes):
                        replay.run(data,variant)
                    for iteration in range(3):
                        for slot,variant in enumerate((("dense","dense"),modes,modes,("dense","dense"))):
                            start=time.perf_counter_ns()
                            observed,feedback=replay.run(data,variant)
                            elapsed=(time.perf_counter_ns()-start)/1e6
                            timers.append(dict(video=video,frame=frame,candidate=name,round=iteration,slot=slot,
                                              variant="dense" if slot in (0,3) else name,ms=elapsed,
                                              observed=float(observed[0,0,0]),recent_observed=float(feedback[-1][0,0])))
                            del observed,feedback
            del dense,ref,d
            print(video,frame,"capture",capture_check["pass"],"ids",event_count,flush=True)
            dump(args.out/"sample_manifest.json",manifests)
            dump(args.out/"layer_diagnostics.json",layer_rows)
            dump(args.out/"temporal_diagnostics.json",temporal_rows)
            dump(args.out/"numerical.json",checks)
            if timers:
                write_csv(args.out/"timing.csv",timers)
    dump(args.out/"environment.json",dict(torch=torch.__version__,threads=torch.get_num_threads(),
         interop=torch.get_num_interop_threads(),mkl=torch.backends.mkl.is_available(),
         seed=20261209,sampled_query_ids=idx.tolist(),frames=FRAMES,timed=TIMED,
         affinity="OS default",scope="PC CPU FP32, no device or model video runs"))

if __name__=="__main__":
    with torch.inference_mode():
        main()
