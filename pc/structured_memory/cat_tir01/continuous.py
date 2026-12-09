"""Continuous P1 CPU replay with an R3 Bank: T0/T1/T2 fixed-slot controls."""
from __future__ import annotations
import argparse,csv,gc,hashlib,importlib.util,json,math,platform,sys,time
from pathlib import Path
import numpy as np
import torch
from incremental import SlotCache
def import_kvr(path):
    spec=importlib.util.spec_from_file_location("kvr_reference",path)
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
    return module
def load_frame(folder,m):
    memory=torch.from_numpy(np.load(folder/"memory.npy",allow_pickle=False))
    pos=torch.from_numpy(np.load(folder/"memory_pos.npy",allow_pickle=False))
    version=m.sha(memory[:4096].numpy().tobytes()+pos[:4096].numpy().tobytes())
    return {"curr":torch.from_numpy(np.load(folder/"curr.npy",allow_pickle=False)),
      "curr_pos":torch.from_numpy(np.load(folder/"curr_pos.npy",allow_pickle=False)),
      "memory":memory,"memory_pos":pos,
      "history":[torch.from_numpy(np.load(folder/f"history_mask{l}.npy",allow_pickle=False).astype(np.bool_)) for l in range(4)],
      "condition_version":version}
def make_class(m):
    class TIRReplay(m.FiveStrategyReplay):
        mode="T0"
        caches=None
        @torch.inference_mode()
        def cross_attention(self,base,layer,tgt,frame,strategy,banks,diagnostic,fixed_ids):
            if self.mode=="T0" or (self.mode=="T23" and layer<2):
                return super().cross_attention(base,layer,tgt,frame,strategy,banks,diagnostic,fixed_ids)
            start=time.perf_counter()
            module=base.cross_attn_image
            memory,memory_pos=frame["memory"],frame["memory_pos"]
            history=frame["history"][layer]
            num_excl=int(memory.shape[0]-28672)
            memory=memory.transpose(0,1);memory_pos=memory_pos.transpose(0,1)
            query_pos=frame["curr_pos"].transpose(0,1)
            tgt2=base.norm2(tgt)
            q=tgt2+query_pos if base.pos_enc_at_cross_attn_queries else tgt2
            q_projected=module._separate_heads(module.q_proj(q),module.num_heads)
            q_score=m.rotate_real(q_projected,self.query_cos,self.query_sin)
            k=memory+memory_pos if base.pos_enc_at_cross_attn_keys else memory
            dynamic_k=torch.cat((k[:,4096:24576][:,history],k[:,24576:]),dim=1)
            dynamic_v=torch.cat((memory[:,4096:24576][:,history],memory[:,24576:]),dim=1)
            history_ids=4096+torch.nonzero(history,as_tuple=False).flatten()
            tail_ids=torch.arange(24576,28672,dtype=torch.int64)
            dynamic_positions=torch.cat((history_ids,tail_ids))
            bank=banks[layer]
            key=self.key(layer,frame["condition_version"])
            bank.validate(key)
            dynamic_post=self.project_rope(module,dynamic_k,dynamic_positions,num_excl)
            k_score=torch.cat((bank.k_post_rope,dynamic_post),dim=2)
            if fixed_ids is None:
                result=self.attention_mass_scores(q_score,k_score,method="S64")
                block_scores=result.block_scores
                block_ids=self.select_block_ids(block_scores,128)
            else:
                block_scores=None;block_ids=np.asarray(fixed_ids[layer],dtype=np.int64)
            dynamic_projected_v=module._separate_heads(module.v_proj(dynamic_v),module.num_heads)
            cache=self.caches[layer]
            version=tuple(sorted(key.items()))
            pack_start=time.perf_counter()
            change=cache.update(block_ids,bank.k_post_rope[0,0],bank.v_projected[0,0],version,copy_all=self.mode=="T1")
            cache.refresh_dynamic(dynamic_post[0,0],dynamic_projected_v[0,0])
            pack_ms=(time.perf_counter()-pack_start)*1000
            k_main=cache.k[:cache.active_tokens].view(1,1,cache.active_tokens,256);v_main=cache.v[:cache.active_tokens].view(1,1,cache.active_tokens,256)
            prepare_ms=(time.perf_counter()-start)*1000
            scores=q_score@k_main.transpose(-2,-1)/math.sqrt(256)
            prob=torch.softmax(scores,dim=-1)
            attn=prob@v_main
            out=module.out_proj(module._recombine_heads(attn))
            rope_count=scores.shape[-1]-num_excl
            recent_start=rope_count-4096
            recent=(scores[0,0,:,recent_start:rope_count],v_main[:,:,recent_start:rope_count])
            detail={"layer":layer,"block_ids":np.asarray(block_ids),"token_ids":self.indices_from_blocks(block_ids),
                "change":change,"pack_ms":pack_ms,"selector_kv_prepare_ms":prepare_ms,
                "cross_attention_ms":(time.perf_counter()-start)*1000,
                "cache_allocated_bytes":bank.allocated_bytes()+cache.k.numel()*4+cache.v.numel()*4,
                "condition_k_projection_tokens":0,"condition_v_miss_tokens":0,
                "compact_kv_logical_bytes":(k_main.numel()+v_main.numel())*4,
                "attention_scores_logical_bytes":scores.numel()*4}
            if diagnostic:
                detail.update({"condition_k":k_score[:,:,:4096],"block_scores":block_scores,
                  "selected_condition_v":cache.strict_condition()[1].view(1,1,2048,256),
                  "compact_k":k_main,"compact_v":v_main,"cross_output":out,
                  "recent_scores":recent[0],"recent_v":recent[1]})
            return out,recent,detail
    return TIRReplay
def reset(replay,mode):
    replay.mode=mode
    replay.caches=([None,None,SlotCache(32),SlotCache(32)] if mode=="T23" else [SlotCache(32) for _ in range(4)]) if mode!="T0" else None
def selected_events(folder):
    events=json.loads((folder/"selection_events.json").read_text(encoding="utf-8"))
    return {(int(e["frame"]),int(e["layer"])):e for e in events if e.get("event")=="condition_select"}
def paths(a):
    return {"bike-packing":a.old/"bike-packing","drift-straight":a.old/"drift-straight",
      **{name:a.new/name for name in ("dog","kite-surf","goat","soapbox")}}
def preflight(folders):
    info={}
    for name,p in folders.items():
        manifest=json.loads((p/"capture_manifest.json").read_text(encoding="utf-8"))
        events=selected_events(p)
        frames=list(range(7,18))
        required=all((p/f"F{f:02d}"/"memory.npy").exists() and (p/f"F{f:02d}"/"reference_ma_output.npy").exists() for f in frames)
        if manifest.get("status")!="PASS" or len(events)!=44 or not required:raise RuntimeError(name+" missing capture")
        hashes=[]
        for f in frames:
            x=np.load(p/f"F{f:02d}"/"memory.npy",mmap_mode="r")
            y=np.load(p/f"F{f:02d}"/"memory_pos.npy",mmap_mode="r")
            h=hashlib.sha256(np.ascontiguousarray(x[:4096]).tobytes()+np.ascontiguousarray(y[:4096]).tobytes()).hexdigest()
            hashes.append(h)
        if len(set(hashes))!=1:raise RuntimeError(name+" condition source changed")
        info[name]={"capture_schema":manifest.get("schema"),"capture_status":manifest.get("status"),
            "event_count":len(events),"online_frames":frames,"condition_version_prefix":hashes[0][:12],
            "capture_manifest_sha256":hashlib.sha256((p/"capture_manifest.json").read_bytes()).hexdigest(),
            "old_recent_smr_independent":name in ("dog","kite-surf","goat","soapbox")}
    return info
def latest_frame_p1(a):
    p=a.output/"continuous_p1_events.csv"
    return p
def run_correctness(r,folders,m,a):
    rows=[]
    for name,p in folders.items():
        events=selected_events(p);first=load_frame(p/"F07",m)
        banks=r.replay.initialize("R3",first["memory"][:4096],first["memory_pos"][:4096],first["condition_version"])
        modes=("T0","T1","T2","T23")
        states={}
        for mode in modes:
            reset(r.replay,mode);states[mode]=r.replay.caches
        for f in range(7,18):
            folder=p/f"F{f:02d}";frame=load_frame(folder,m)
            baseline_smr={}
            for mode in modes:
                r.replay.mode=mode;r.replay.caches=states[mode]
                with torch.inference_mode():output,details=r.replay.forward(frame,"R3",banks,diagnostic=True)
                ref=torch.from_numpy(np.load(folder/"reference_ma_output.npy",allow_pickle=False))
                err=float((output-ref).abs().max())
                if not torch.allclose(output,ref,atol=1e-4,rtol=1e-4):
                    raise AssertionError((name,f,mode,"MA",err))
                for layer,d in enumerate(details):
                    ids=np.asarray(events[(f,layer)]["block_ids"],dtype=np.int64)
                    if not np.array_equal(d["block_ids"],ids):
                        raise AssertionError((name,f,mode,layer,"selector"))
                    cross_ref=torch.from_numpy(np.load(folder/f"reference_cross_output_l{layer}.npy",allow_pickle=False))
                    cross_err=float((d["cross_output"]-cross_ref).abs().max())
                    if not torch.allclose(d["cross_output"],cross_ref,atol=1e-4,rtol=1e-4):
                        raise AssertionError((name,f,mode,layer,"cross",cross_err))
                    recent=d["recent_scores"]
                    mass=torch.softmax(recent,dim=-1).mean(0)
                    top=torch.topk(mass,204,sorted=True).indices
                    if mode=="T0":baseline_smr[layer]=(recent.clone(),mass.clone(),top.clone())
                    ref_recent,ref_mass,ref_top=baseline_smr[layer]
                    raw_err=float((recent-ref_recent).abs().max())
                    mass_err_same=float((mass-ref_mass).abs().max())
                    rank_same=bool(torch.equal(top,ref_top))
                    if raw_err>1e-4 or mass_err_same>1e-4 or not rank_same:
                        raise AssertionError((name,f,mode,layer,"same_backend_SMR",raw_err,mass_err_same,rank_same))
                    independent=name not in ("bike-packing","drift-straight")
                    if independent:
                        captured_mass=torch.from_numpy(np.load(folder/f"recent_smr_mass_l{layer}.npy",allow_pickle=False))
                        mass_err=float((mass-captured_mass).abs().max())
                        cap_order=torch.from_numpy(np.load(folder/f"recent_smr_top204_order_l{layer}.npy",allow_pickle=False).astype(np.int64))
                        cap_set=torch.from_numpy(np.load(folder/f"recent_smr_ids_l{layer}.npy",allow_pickle=False).astype(np.int64))
                        set_equal=bool(torch.equal(top.sort().values,cap_set.sort().values))
                        order_equal=bool(torch.equal(top,cap_order))
                        if mass_err>1e-4 or not set_equal:
                            raise AssertionError((name,f,mode,layer,"captured_SMR",mass_err,set_equal,order_equal))
                    else:mass_err=None;set_equal=None;order_equal=None
                    if mode!="T0" and not (mode=="T23" and layer<2):
                        c=r.replay.caches[layer];bank=banks[layer]
                        token=torch.from_numpy(r.replay.indices_from_blocks(ids))
                        if not torch.equal(c.strict_condition()[0],bank.k_post_rope[0,0].index_select(0,token)):
                            raise AssertionError((name,f,mode,layer,"condition K"))
                        if not torch.equal(c.strict_condition()[1],bank.v_projected[0,0].index_select(0,token)):
                            raise AssertionError((name,f,mode,layer,"condition V"))
                    row={"sequence":name,"frame":f,"layer":layer,"mode":mode,"ma_max_abs":err,
                        "cross_max_abs":cross_err,"recent_raw_max_abs_vs_T0":raw_err,
                        "recent_mass_max_abs_vs_T0":mass_err_same,"recent_mass_max_abs_vs_capture":mass_err,
                        "top204_set_equal_to_capture":set_equal,"top204_order_equal_to_capture":order_equal,
                        "same_backend_top204_order_equal":rank_same,"recent_smr_independent":independent,
                        "nonfinite":int((~torch.isfinite(output)).sum()+(~torch.isfinite(recent)).sum()),
                        "top204_boundary_gap":float(torch.topk(mass,205,sorted=True).values[203]-torch.topk(mass,205,sorted=True).values[204])}
                    if "change" in d:row.update(d["change"])
                    rows.append(row)
                print("CHECK",name,f,mode,"PASS",flush=True)
    write_csv(a.output/"continuous_correctness.csv",rows)
    summary={"rows":len(rows),"max_ma_abs":max(x["ma_max_abs"] for x in rows),
        "max_cross_abs":max(x["cross_max_abs"] for x in rows),
        "max_recent_raw_abs_vs_T0":max(x["recent_raw_max_abs_vs_T0"] for x in rows),
        "max_recent_mass_abs_vs_T0":max(x["recent_mass_max_abs_vs_T0"] for x in rows),
        "max_recent_mass_abs_vs_capture":max(x["recent_mass_max_abs_vs_capture"] for x in rows if x["recent_smr_independent"]),
        "captured_top204_set_equal":all(x["top204_set_equal_to_capture"] for x in rows if x["recent_smr_independent"]),
        "captured_rank_mismatches":sum(x["top204_order_equal_to_capture"] is False for x in rows if x["recent_smr_independent"]),
        "same_backend_top204_order_equal":all(x["same_backend_top204_order_equal"] for x in rows),
        "min_boundary_gap":min(x["top204_boundary_gap"] for x in rows),
        "nonfinite":sum(x["nonfinite"] for x in rows)}
    return summary

def write_csv(p,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with p.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
def run_performance(r,folders,m,a):
    if a.rounds<4:raise ValueError("four rounds for balanced four-variant order")
    rows=[];layer_rows=[]
    order_by_round=(("T0","T1","T2","T23"),("T1","T23","T0","T2"),("T2","T0","T23","T1"),("T23","T2","T1","T0"))
    environment={"torch":torch.__version__,"python":sys.version.split()[0],
      "platform":platform.platform(),"processor":platform.processor(),
      "intraop_threads":torch.get_num_threads(),"interop_threads":torch.get_num_interop_threads(),
      "float32_matmul_precision":"highest","backend":"CPU FP32",
      "cuda_used":False,"timing":"time.perf_counter wall clock, synchronous CPU, inputs loaded outside frame timer",
      "boundary":"R3 Bank initialization plus four-layer serial self-attention, dynamic S64 selector, compact cross-attention, FFN and recent; excludes capture/input load and full model E2E",
      "physical_dram_counters":"UNKNOWN","peak_memory_source":"Windows GetProcessMemoryInfo"}
    (a.output/"performance_environment.json").write_text(json.dumps(environment,indent=2)+"\n",encoding="utf-8")
    for name,p in folders.items():
        first=load_frame(p/"F07",m)
        # Warm each variant with fresh Bank and cache. Warm results are discarded.
        for mode in ("T0","T1","T2","T23"):
            banks=r.replay.initialize("R3",first["memory"][:4096],first["memory_pos"][:4096],first["condition_version"])
            reset(r.replay,mode)
            with torch.inference_mode():out,_=r.replay.forward(first,"R3",banks,diagnostic=False)
            float(out[0,0,0]);del out,banks;gc.collect()
        for round_id in range(a.rounds):
            order=order_by_round[round_id%4]
            for order_index,mode in enumerate(order):
                start=time.perf_counter()
                banks=r.replay.initialize("R3",first["memory"][:4096],first["memory_pos"][:4096],first["condition_version"])
                reset(r.replay,mode)
                init_ms=(time.perf_counter()-start)*1000
                cumulative=init_ms
                for f in range(7,18):
                    frame=load_frame(p/f"F{f:02d}",m)
                    started=time.perf_counter()
                    with torch.inference_mode():out,details=r.replay.forward(frame,"R3",banks,diagnostic=False)
                    observed=float(out[0,0,0])
                    frame_ms=(time.perf_counter()-started)*1000
                    cumulative+=frame_ms
                    pack_ms=sum(d.get("pack_ms",0) for d in details)
                    payload_ms=sum(d.get("change",{}).get("payload_ms",0) for d in details)
                    metadata_ms=sum(d.get("change",{}).get("metadata_ms",0) for d in details)
                    add=sum(d.get("change",{}).get("added",0) for d in details)
                    written=sum(d.get("change",{}).get("written",0) for d in details)
                    mem=m.process_memory()
                    rows.append({"sequence":name,"round":round_id,"order_index":order_index,"mode":mode,
                      "frame":f,"online_N":f-6,"init_ms":init_ms,"frame_ms":frame_ms,
                      "cumulative_ms":cumulative,"output_observed":observed,
                      "pack_ms":pack_ms,"metadata_ms":metadata_ms,"payload_ms":payload_ms,
                      "selected_add_blocks":add,"condition_written_blocks":written,
                      "full_rebuild_layers":sum(d.get("change",{}).get("full",False) for d in details),
                      "selector_kv_prepare_ms":sum(d["selector_kv_prepare_ms"] for d in details),
                      "cross_attention_ms":sum(d["cross_attention_ms"] for d in details),
                      "condition_k_projection_tokens":sum(d["condition_k_projection_tokens"] for d in details),
                      "bank_bytes":sum(bank.allocated_bytes() for bank in banks),
                      "compact_extra_bytes":sum(c.k.numel()*4+c.v.numel()*4 for c in r.replay.caches if c is not None) if mode!="T0" else 0,
                      "logical_condition_write_bytes":written*16*256*4*2,
                      "logical_dynamic_tail_write_bytes":sum((d["compact_kv_logical_bytes"]//2-2048*256*4)*2 for d in details) if mode!="T0" else 0,
                      "actual_api_copy_calls":"index_copy_ twice per active layer plus two dynamic copy_ calls" if mode!="T0" else "index_select + cat per K/V layer",
                      **mem})
                    for layer,d in enumerate(details):
                        ch=d.get("change",{})
                        layer_rows.append({"sequence":name,"round":round_id,"order_index":order_index,
                          "mode":mode,"frame":f,"layer":layer,"selector_kv_prepare_ms":d["selector_kv_prepare_ms"],
                          "cross_attention_ms":d["cross_attention_ms"],"pack_ms":d.get("pack_ms",0),
                          "metadata_ms":ch.get("metadata_ms",0),"payload_ms":ch.get("payload_ms",0),
                          "added":ch.get("added"),"removed":ch.get("removed"),"written":ch.get("written"),
                          "full":ch.get("full"),"reason":ch.get("reason"),
                          "effective_kv_tokens":d["compact_kv_logical_bytes"]//(2*256*4),
                          "logical_condition_write_bytes":ch.get("written",0)*16*256*4*2})
                    del out,details
                print("PERF",name,round_id,mode,round(cumulative,3),flush=True)
                write_csv(a.output/"performance_raw.csv",rows)
                write_csv(a.output/"performance_layer_raw.csv",layer_rows)
                del banks;gc.collect()
    return {"rows":len(rows),"videos":len(folders),"rounds":a.rounds,"variants":["T0","T1","T2","T23"]}

def main():
    ap=argparse.ArgumentParser()
    for n in ("source-workspace","kvr-source","old","new","output"):
        ap.add_argument("--"+n,type=Path,required=True)
    ap.add_argument("--mode",choices=("preflight","correctness","performance"),required=True)
    ap.add_argument("--rounds",type=int,default=3)
    a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    m=import_kvr(a.kvr_source)
    folders=paths(a);pf=preflight(folders)
    (a.output/"continuous_source_audit.json").write_text(json.dumps(pf,indent=2)+"\n",encoding="utf-8")
    if a.mode=="preflight":print(json.dumps({"videos":list(pf),"events":sum(x["event_count"] for x in pf.values())}));return
    args=type("Args",(),{"source_workspace":a.source_workspace})()
    r=m.Runner(args);r.replay.__class__=make_class(m)
    if a.mode=="correctness":
        summary=run_correctness(r,folders,m,a)
        (a.output/"continuous_correctness_summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
        print(json.dumps(summary));return
    summary=run_performance(r,folders,m,a)
    (a.output/"performance_run_summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(summary))
if __name__=="__main__":main()
