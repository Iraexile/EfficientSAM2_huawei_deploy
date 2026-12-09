"""CAT-TIR-01 correctness, synthetic edge cases and real isolated P1 snapshots."""
import argparse,csv,json,time
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from incremental import SlotCache,InvalidSelection,BLOCK_TOKENS,full_same_order
def synthetic():
    rng=np.random.default_rng(20261209);k=torch.from_numpy(rng.standard_normal((4096,256),dtype=np.float32))
    v=torch.from_numpy(rng.standard_normal((4096,256),dtype=np.float32))
    a=list(range(128));c=SlotCache(32);res=[]
    def check(name,ids,version,expected,force_full=False):
        x=c.update(ids,k,v,version,force_full=force_full)
        if x["reason"]!=expected:raise AssertionError((name,x,expected))
        s=c.strict_condition()[0]
        expected_k=k.index_select(0,torch.from_numpy(BLOCK_TOKENS[np.asarray(ids)].reshape(-1).copy()).sort().values)
        if not torch.equal(s,expected_k):raise AssertionError(name+" identity")
        res.append({"case":name,**x})
    check("init",a,"object1_layer0_bankA","stale")
    check("same",a,"object1_layer0_bankA","delta")
    b=list(range(1,129));check("one_add_one_delete",b,"object1_layer0_bankA","delta")
    complement=list(range(128,256));check("high_churn_rebuild",complement,"object1_layer0_bankA","threshold")
    check("version_invalidation",complement,"object1_layer0_bankB","stale")
    check("object_layer_switch",complement,"object2_layer3_bankA","stale")
    check("forced_full",complement,"object2_layer3_bankA","forced",True)
    for name,bad in (("duplicate",[0]*128),("too_short",list(range(127))),("out_of_range",list(range(127))+[256])):
        old=c.bits[:]
        try:c.update(bad,k,v,"object2_layer3_bankA")
        except InvalidSelection:pass
        else:raise AssertionError(name)
        if not c.valid or c.bits!=old:raise AssertionError(name+" corrupted state")
        res.append({"case":name,"rejected":True})
    return res
def evaluate(z,k,v):
    q=torch.from_numpy(z["q_post"][0,0])
    scores=q@k.T/16
    probabilities=torch.softmax(scores,dim=-1)
    output=torch.nn.functional.linear(probabilities@v,torch.from_numpy(z["out_proj_weight"]),torch.from_numpy(z["out_proj_bias"]))
    recent=scores[:,3068:7164]
    captured=torch.from_numpy(z["recent_scores"][0,0])
    mass=torch.softmax(recent,dim=-1).mean(0)
    mass_ref=torch.softmax(captured,dim=-1).mean(0)
    top=torch.topk(mass,204,sorted=True).indices
    top_ref=torch.topk(mass_ref,204,sorted=True).indices
    return dict(out_error=float((output-torch.from_numpy(z["output_ref"][0])).abs().max()),
        recent_error=float((recent-captured).abs().max()),
        mass_error=float((mass-mass_ref).abs().max()),
        top_set_equal=bool(torch.equal(top.sort().values,top_ref.sort().values)),
        top_order_equal=bool(torch.equal(top,top_ref)),
        boundary_gap=float(torch.topk(mass_ref,205,sorted=True).values[203]-torch.topk(mass_ref,205,sorted=True).values[204]),
        nonfinite=int((~torch.isfinite(output)).sum()+(~torch.isfinite(recent)).sum()))
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--manifest",type=Path,required=True)
    ap.add_argument("--private-cases",type=Path,required=True);ap.add_argument("--output",type=Path,required=True)
    a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.set_float32_matmul_precision("highest")
    controls=synthetic()
    cases=json.loads(a.manifest.read_text(encoding="utf-8"))["cases"]
    groups=defaultdict(list)
    for e in cases:groups[(e["sequence"],int(e["object_id"]),int(e["layer"]))].append(e)
    rows=[];missing=[]
    for key,events in sorted(groups.items()):
        c=SlotCache(32);first_k=None;first_v=None
        for e in sorted(events,key=lambda x:x["frame"]):
            p=a.private_cases/e["case_id"]/"replay.npz"
            if not p.exists():missing.append(e["case_id"]);continue
            with np.load(p) as z:
                bk=z["k_full_post"][0,0,:4096];bv=z["v_full_post"][0,0,:4096]
                if first_k is None:first_k=bk.copy();first_v=bv.copy()
                if not np.array_equal(first_k,bk) or not np.array_equal(first_v,bv):
                    raise AssertionError(e["case_id"]+" Bank changed")
                kbank=torch.from_numpy(bk);vbank=torch.from_numpy(bv)
                ids=e["block_ids"];t=time.perf_counter_ns()
                change=c.update(ids,kbank,vbank,key)
                kd=torch.from_numpy(z["k_selected_post"][0,0,2048:])
                vd=torch.from_numpy(z["v_selected_post"][0,0,2048:])
                c.refresh_dynamic(kd,vd)
                strict_k,strict_v=c.strict_condition()
                exp_k=torch.from_numpy(z["k_selected_post"][0,0,:2048])
                exp_v=torch.from_numpy(z["v_selected_post"][0,0,:2048])
                if not torch.equal(strict_k,exp_k) or not torch.equal(strict_v,exp_v):
                    raise AssertionError(e["case_id"]+" condition K/V identity")
                full_k,full_v=full_same_order(c.slot_to_block,kbank,vbank,kd,vd)
                if not torch.equal(full_k,c.k) or not torch.equal(full_v,c.v):
                    raise AssertionError(e["case_id"]+" same-order full")
                diag=evaluate(z,c.k,c.v)
                if diag["out_error"]>1e-4 or diag["recent_error"]>1e-4 or not diag["top_set_equal"] or not diag["top_order_equal"] or diag["nonfinite"]:
                    raise AssertionError((e["case_id"],diag))
                rows.append({"case_id":e["case_id"],"sequence":e["sequence"],"frame":e["frame"],"layer":e["layer"],"object_id":e["object_id"],"gap_from_previous":None if len(rows)==0 else None,
                    **change,**diag})
            print(e["case_id"],"PASS",flush=True)
    if missing:print("MISSING",len(missing))
    fields=list(rows[0])
    with (a.output/"p1_snapshot_correctness.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    result={"scope":"isolated P1 snapshots, not contiguous F7-F17 replay or full B2",
        "cases":len(rows),"missing":missing,"controls":controls,
        "max_output_error":max(r["out_error"] for r in rows),
        "max_recent_error":max(r["recent_error"] for r in rows),
        "max_mass_error":max(r["mass_error"] for r in rows),
        "min_top204_boundary_gap":min(r["boundary_gap"] for r in rows),
        "all_top204_set_and_order":all(r["top_set_equal"] and r["top_order_equal"] for r in rows),
        "nonfinite":sum(r["nonfinite"] for r in rows)}
    (a.output/"p1_snapshot_summary.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k not in ("controls","missing")}))
if __name__=="__main__":main()
