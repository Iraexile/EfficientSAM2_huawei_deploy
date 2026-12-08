"""Merge CAT-01 side diagnostics and produce separate mechanism summaries."""
import csv
import json
from pathlib import Path
import statistics
import numpy as np

EVIDENCE=Path(__file__).resolve().parent/"evidence"

def merge(name,parts):
    rows=[]
    for part in sorted(EVIDENCE.glob(parts)):
        with part.open(newline="",encoding="utf-8") as f:rows.extend(csv.DictReader(f))
    assert rows,(name,parts)
    with (EVIDENCE/name).open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    return rows

def main():
    smr=merge("screen_smr.csv","screen_smr_part[0-9].csv")
    assert len(smr)==48 and len({x["case_id"] for x in smr})==12
    smr_stats={}
    for strategy in ("CPU_D_vs_P1_GPU","Q","KV","H"):
        part=[x for x in smr if x["strategy"]==strategy]
        smr_stats[strategy]=dict(cases=len(part),
            max_recent_score_abs=max(float(x["score_max_abs"]) for x in part),
            max_mean_prob_abs=max(float(x["mean_prob_max_abs"]) for x in part),
            total_top204_set_mismatch=sum(int(x["top204_set_mismatch"]) for x in part),
            cases_with_rank_mismatch=sum(int(x["top204_rank_mismatch"])>0 for x in part),
            minimum_dense_cutoff_margin=min(float(x["dense_cutoff_margin"]) for x in part))
    (EVIDENCE/"screen_smr_stats.json").write_text(json.dumps(smr_stats,indent=2)+"\n")
    checks=merge("condition_checks.csv","condition_part[0-9]_checks.csv")
    raw=merge("condition_timings.csv","condition_part[0-9]_timings.csv")
    assert len(checks)==36 and len(raw)==864
    grouped={}
    for row in raw:
        key=(row["case_id"],row["strategy"],int(row["round"]))
        grouped.setdefault(key,[]).append(row)
    paired=[]
    for (case,strategy,round_no),rows in sorted(grouped.items()):
        rows.sort(key=lambda x:int(x["slot"]))
        assert [x["variant"] for x in rows]==["D",strategy,strategy,"D"]
        assert all(int(x["active_workers"])==(1 if x["variant"]=="D" else 4) for x in rows)
        for metric in ("total_ms","kernel_ms","pack_ms","merge_ms"):
            d=(float(rows[0][metric])+float(rows[3][metric]))/2
            c=(float(rows[1][metric])+float(rows[2][metric]))/2
            paired.append(dict(case_id=case,strategy=strategy,round=round_no,metric=metric,
                               dense=d,candidate=c,delta_ms=d-c,speedup=d/c if c else None))
    with (EVIDENCE/"condition_paired_rounds.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(paired[0]));writer.writeheader();writer.writerows(paired)
    stats={}
    for strategy in ("Q","KV","H"):
        stats[strategy]={}
        for metric in ("total_ms","kernel_ms","pack_ms","merge_ms"):
            subset=[x for x in paired if x["strategy"]==strategy and x["metric"]==metric]
            cases=sorted(set(x["case_id"] for x in subset))
            case_speedups={case:statistics.mean(x["dense"] for x in subset if x["case_id"]==case)/
                                statistics.mean(x["candidate"] for x in subset if x["case_id"]==case)
                           for case in cases}
            stats[strategy][metric]=dict(mean_dense_ms=statistics.mean(x["dense"] for x in subset),
                mean_candidate_ms=statistics.mean(x["candidate"] for x in subset),
                macro_mean_speedup=statistics.mean(case_speedups.values()),
                case_speedups=case_speedups)
    doc={"boundary":"isolated condition only; no other Memory, recent score or output projection",
         "checks":len(checks),"failures":sum(x["pass_gate"]!="True" for x in checks),
         "timing_rows":len(raw),"case_count":12,"metrics":stats}
    (EVIDENCE/"condition_stats.json").write_text(json.dumps(doc,indent=2)+"\n")
    print(json.dumps({"smr":smr_stats,"condition_speedup":
        {s:stats[s]["total_ms"]["macro_mean_speedup"] for s in stats}}))
if __name__=="__main__":main()
