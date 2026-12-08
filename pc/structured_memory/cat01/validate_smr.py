"""CAT-01 offline recent-score and SMR Top-204 diagnostic (outside timing)."""
import argparse
import csv
import json
import os
from pathlib import Path
import torch
import bench

HERE=Path(__file__).resolve().parent
EVIDENCE=HERE/"evidence"
KEEP=204

def mean_softmax(scores):
    total=torch.zeros(scores.shape[1],dtype=torch.float64)
    for first in range(0,scores.shape[0],128):
        total+=torch.softmax(scores[first:first+128],dim=-1).double().sum(dim=0)
    return (total/scores.shape[0]).float()

def top(scores):
    mean=mean_softmax(scores)
    ids=torch.topk(mean,KEEP+1).indices
    return ids[:KEEP],(mean[ids[KEEP-1]]-mean[ids[KEEP]]).item(),mean

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--shard",required=True)
    a=p.parse_args()
    idx,count=map(int,a.shard.split("/"))
    ids=tuple(c for n,c in enumerate(bench.screen_cases()) if n%count==idx)
    affinity=bench.affinity_four()
    torch.set_num_interop_threads(1)
    rows=[]
    for case_id in ids:
        data=bench.load_case(case_id)
        with torch.no_grad():
            torch.set_num_threads(4)
            dense,recent,_=bench.execute(data,"D")
            dense_ids,margin,dense_mean=top(recent)
            gpu_ids,gpu_margin,gpu_mean=top(data["recent_ref"])
            rows.append(dict(case_id=case_id,strategy="CPU_D_vs_P1_GPU",
                score_max_abs=(recent-data["recent_ref"]).abs().max().item(),
                mean_prob_max_abs=(dense_mean-gpu_mean).abs().max().item(),
                top204_set_mismatch=len(set(dense_ids.tolist())^set(gpu_ids.tolist()))//2,
                top204_rank_mismatch=int((dense_ids!=gpu_ids).sum().item()),
                dense_cutoff_margin=margin,candidate_cutoff_margin=gpu_margin))
            for strategy in ("Q","KV","H"):
                torch.set_num_threads(1)
                _,candidate,_=bench.execute(data,strategy)
                ids_candidate,candidate_margin,mean_candidate=top(candidate)
                rows.append(dict(case_id=case_id,strategy=strategy,
                    score_max_abs=(candidate-recent).abs().max().item(),
                    mean_prob_max_abs=(mean_candidate-dense_mean).abs().max().item(),
                    top204_set_mismatch=len(set(dense_ids.tolist())^set(ids_candidate.tolist()))//2,
                    top204_rank_mismatch=int((dense_ids!=ids_candidate).sum().item()),
                    dense_cutoff_margin=margin,candidate_cutoff_margin=candidate_margin))
                print("SMR",case_id,strategy,rows[-1]["top204_set_mismatch"],
                      rows[-1]["top204_rank_mismatch"],flush=True)
    output=EVIDENCE/f"screen_smr_part{idx}.csv"
    with output.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (EVIDENCE/f"screen_smr_part{idx}_method.json").write_text(json.dumps({
        "cases":ids,"affinity":affinity,"keep":KEEP,
        "rule":"torch.softmax(recent_scores, dim=-1).mean(0); Top-204",
        "calculation":"128-row chunks, float64 accumulation of float32 softmax; outside timing",
        "source":"vendor sam2_base_mem_filter.py get_topk_mask and update queue",
        "source_limit":"Ranking diagnostic, not an online next-frame feedback replay"
    },indent=2)+"\n")
    print(json.dumps({"cases":len(ids),"rows":len(rows),
                      "candidate_set_mismatches":sum(x["top204_set_mismatch"] for x in rows if x["strategy"]!="CPU_D_vs_P1_GPU")}))
if __name__=="__main__":main()
