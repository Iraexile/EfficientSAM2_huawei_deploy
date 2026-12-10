"""CFA-02.1 formal ABBA pairs, uncertainty and Oracle-inclusive accounting."""
import argparse
import csv
import json
from pathlib import Path
import statistics
import numpy as np


def read(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", encoding="utf-8", newline="") as h:
        w = csv.DictWriter(h, fieldnames=fields, lineterminator="\n"); w.writeheader(); w.writerows(rows)


def stats(values):
    x = np.array(values, dtype=float)
    return dict(n=len(x), mean=float(x.mean()), p50=float(np.quantile(x, .5)),
        p90=float(np.quantile(x, .9)), p99=float(np.quantile(x, .99)), sd=float(x.std(ddof=1)) if len(x)>1 else 0.0,
        min=float(x.min()), max=float(x.max()))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--c",required=True,type=Path); p.add_argument("--ab",required=True,type=Path)
    p.add_argument("--p1",required=True,type=Path); p.add_argument("--out",required=True,type=Path)
    args=p.parse_args(); args.out.mkdir(parents=True,exist_ok=True)
    timing=read(args.c/"timing.csv"); support=read(args.ab/"support.csv"); macros=read(args.p1/"b_macro_corrected.csv")
    selection=json.loads((args.c/"selection.json").read_text()); g=int(selection["selected_fixed"].split("g")[1])
    pairs=[]
    keys=sorted(set((r["video"],int(r["frame"]),int(r["layer"]),r["config"],r["candidate"],int(r["round"])) for r in timing))
    for key in keys:
        rows=[r for r in timing if (r["video"],int(r["frame"]),int(r["layer"]),r["config"],r["candidate"],int(r["round"]))==key]
        b0=[float(r["ms"]) for r in rows if r["variant"]=="B0"]; candidate=[float(r["ms"]) for r in rows if r["variant"]=="candidate"]
        assert len(b0)==len(candidate)==2
        pairs.append(dict(video=key[0],frame=key[1],layer=key[2],config=key[3],candidate=key[4],round=key[5],
            b0_ms=np.mean(b0),candidate_ms=np.mean(candidate),delta_ms=np.mean(candidate)-np.mean(b0),
            speedup=np.mean(b0)/np.mean(candidate),reduction_pct=100*(1-np.mean(candidate)/np.mean(b0))))
    write(args.out/"paired.csv",pairs)
    summary=[]
    for key in sorted(set((r["layer"],r["config"],r["candidate"]) for r in pairs)):
        rows=[r for r in pairs if (r["layer"],r["config"],r["candidate"])==key]
        summary.append(dict(layer=key[0],config=key[1],candidate=key[2],**stats([float(r["delta_ms"]) for r in rows]),
            mean_b0_ms=np.mean([float(r["b0_ms"]) for r in rows]),mean_candidate_ms=np.mean([float(r["candidate_ms"]) for r in rows]),
            mean_reduction_pct=np.mean([float(r["reduction_pct"]) for r in rows]),positive_rounds=sum(float(r["delta_ms"])<0 for r in rows)))
    # Oracle and planning costs are taken from the matching actual state, never summed into a fake E2E.
    oracle=[]
    for row in pairs:
        selected_layers=[2] if row["config"]=="L2" else [3] if row["config"]=="L3" else [2,3]
        if row["config"]=="self":
            selected_layers=[int(row["layer"])]
        oracle_ms=planning_ms=0.0
        for layer in selected_layers:
            s=next(r for r in support if r["video"]==row["video"] and int(r["frame"])==row["frame"] and
                int(r["layer"])==layer and int(r["key_size"])==4 and float(r["tau"])==.995)
            oracle_ms+=float(s["oracle_ms"])+float(s["reduce_ms"])
            if row["candidate"]=="adaptive":
                m=[r for r in macros if r["video"]==row["video"] and int(r["frame"])==row["frame"] and
                    int(r["layer"])==layer and float(r["tau"])==.995 and int(r["g"])==g and r["method"].startswith("B6_")]
                for my in range(4):
                    for mx in range(4):
                        choices=[r for r in m if int(r["macro_y"])==my and int(r["macro_x"])==mx]
                        planning_ms+=float(min(choices,key=lambda r:int(r["c"]))["total_planning_ms"])
        oracle.append(dict(**row,oracle_acquire_reduce_ms=oracle_ms,planning_ms=planning_ms,
            oracle_total_ms=oracle_ms+planning_ms,
            candidate_oracle_inclusive_ms=float(row["candidate_ms"])+oracle_ms+planning_ms,
            semantics="frozen current-state Replay; not a new online Oracle after an approximate preceding layer"))
    write(args.out/"oracle_cost.csv",oracle)
    numerical=read(args.c/"numerical.csv")
    risk=read(args.c/"risk.csv")
    assert len(timing)==1440 and len(pairs)==360 and len(numerical)==120 and len(risk)==96
    assert all(np.isfinite(float(r["ms"])) and np.isfinite(float(r["observed"])) for r in timing)
    assert all(int(r["nonfinite"])==0 for r in numerical)
    assert all(r["pass"]=="True" for r in numerical if r["config"].endswith("tau100"))
    oracle_summary=[]
    for key in sorted(set((r["layer"],r["config"],r["candidate"]) for r in oracle)):
        rows=[r for r in oracle if (r["layer"],r["config"],r["candidate"])==key]
        oracle_summary.append(dict(layer=key[0],config=key[1],candidate=key[2],n=len(rows),
            mean_oracle_acquire_reduce_ms=np.mean([float(r["oracle_acquire_reduce_ms"]) for r in rows]),
            mean_planning_ms=np.mean([float(r["planning_ms"]) for r in rows]),
            mean_candidate_oracle_inclusive_ms=np.mean([float(r["candidate_oracle_inclusive_ms"]) for r in rows]),
            mean_inclusive_delta_vs_b0_ms=np.mean([float(r["candidate_oracle_inclusive_ms"])-float(r["b0_ms"]) for r in rows])))
    approximate=[r for r in numerical if r["config"].startswith("ma_") and r["config"].endswith("tau0.995")]
    result=dict(pairs=summary,oracle_inclusive=oracle_summary,selection=selection,
        evidence_checks=dict(timing_rows=len(timing),paired_rows=len(pairs),numerical_rows=len(numerical),risk_rows=len(risk),
            all_finite=True,approximate_ma_checks=len(approximate),
            approximate_ma_max_abs=max(float(r["max_abs"]) for r in approximate),
            approximate_block_equal=sum(r["block_equal"]=="True" for r in approximate),
            approximate_smr_order_equal=sum(r["smr_order"]=="True" for r in approximate),
            approximate_smr_set_equal=sum(r["smr_set"]=="True" for r in approximate)),
        boundary="Precomputed-plan Self/four-layer MA plus separate Oracle-inclusive accounting; no E2E or causal quality claim.",
        formal_quality="NOT_RUN" if json.loads((args.c/"decision.json").read_text())["all_candidates_all_configs_all_rounds_slower"] else "BLOCKED_missing_two_videos")
    (args.out/"timing_summary.json").write_bytes((json.dumps(result,indent=2)+"\n").encode())
    print(json.dumps(summary,indent=2))

if __name__=="__main__": main()
