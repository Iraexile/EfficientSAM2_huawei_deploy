"""Validate and summarize B.1 device samples, P0/P1 pairing and conservative budgets."""
from __future__ import annotations
import csv,json,re,statistics
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;RAW=ROOT/"results/raw/b1/cpu";OUT=ROOT/"results/b1"
CASES=["bike_f07_o0","blackswan_f25_o0","dogsjump_f33_o2","cows_f52_o0"]
def write_csv(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True);fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w",newline="",encoding="utf-8") as f:w=csv.DictWriter(f,fieldnames=fields,lineterminator="\n");w.writeheader();w.writerows(rows)
def stats(v):return {"n":len(v),"mean_ms":float(np.mean(v)),"p50_ms":float(np.percentile(v,50)),"p90_ms":float(np.percentile(v,90)),"p99_ms":float(np.percentile(v,99)),"sd_ms":float(np.std(v,ddof=1)) if len(v)>1 else 0.0}
def samples(suite):
    p=suite/"samples.csv"
    if not p.is_file():return []
    rows=list(csv.DictReader(p.open(encoding="utf-8")))
    for r in rows:r["ms"]=float(r["ms"])
    return rows
def main():
    summary_rows=[];validation=[];allraw=[];paired=[];memory=[];regimes=[]
    for suite in sorted(RAW.iterdir()) if RAW.is_dir() else []:
        if not suite.is_dir():continue
        probe=(suite/"probe.txt").read_text(encoding="utf-8",errors="replace");rows=samples(suite);allraw.extend({"suite":suite.name,**r} for r in rows)
        compares=re.findall(r"(?:COMPARE|COMPARE_INT)[^\n]*",probe);bad=[x for x in compares if ("violations=" in x and not re.search(r"violations=0(?:\s|$)",x)) or ("nonfinite=" in x and not re.search(r"nonfinite=0(?:\s|$)",x)) or ("exact=" in x and "exact=1" not in x)]
        mark="MVP05_B1_MM_EXIT=0" if suite.name=="memory_management" else "MVP05_B1_EXIT=0"
        validation.append({"suite":suite.name,"samples":len(rows),"compare_lines":len(compares),"bad_compare_lines":bad,"exit_pass":mark in probe,"app_error":(suite/"app_error.txt").exists(),"phase_a_modified":False})
        if suite.name.startswith("memory_") and suite.name!="memory_management":
            vals=[int(x) for x in re.findall(r"PROCESS stage=\S+ vmrss_kb=\d+ vmhwm_kb=(\d+)",probe)];memory.append({"suite":suite.name,"vmhwm_kb":max(vals) if vals else None,"fresh_process":True})
        groups={}
        for r in rows:
            if r.get("phase")!="formal":continue
            key=r.get("model",r.get("component","unknown"));groups.setdefault(key,[]).append(r["ms"])
        for model,v in groups.items():summary_rows.append({"suite":suite.name,"model":model,**stats(v)})
        if suite.name.startswith("p01_"):
            m=re.match(r"p01_(\w+)_L(\d)",suite.name);case,layer=m.group(1),int(m.group(2))
            for rnd in [1,2,3]:
                means={}
                for model in ["p0","p1"]:means[model]=statistics.mean(r["ms"] for r in rows if r["phase"]=="formal" and int(r["round"])==rnd and r["model"]==model)
                paired.append({"case_id":case,"layer":layer,"round":rnd,"p0_mean_ms":means["p0"],"p1_mean_ms":means["p1"],"p0_minus_p1_ms":means["p0"]-means["p1"],"p1_reduction_fraction":(means["p0"]-means["p1"])/means["p0"]})
        if suite.name.startswith("variability_"):
            case=suite.name[len("variability_"):]
            for rnd in [1,2,3]:
                means={mode:statistics.mean(r["ms"] for r in rows if r["phase"]=="formal" and int(r["round"])==rnd and r["model"]==mode) for mode in ["a0","a3"]}
                regimes.append({"case_id":case,"round":rnd,"a0_mean_ms":means["a0"],"a3_mean_ms":means["a3"],"T_available_ms":means["a0"]-means["a3"],"T_budget_10_ms":.9*means["a0"]-means["a3"],"same_process_prebuilt":True})
    write_csv(OUT/"device_raw_samples.csv",allraw);write_csv(OUT/"device_validation.csv",validation);write_csv(OUT/"device_latency_summary.csv",summary_rows);write_csv(OUT/"p0_p1_paired_rounds.csv",paired);write_csv(OUT/"p0_p1_fresh_process_memory.csv",memory);write_csv(OUT/"same_process_a0_a3_rounds.csv",regimes)
    # Four-layer Selector overhead and Phase A budget diagnostic, not a new performance gate.
    phase=list(csv.DictReader((ROOT/"results/abba/paired_rounds.csv").open(encoding="utf-8")));budget=[]
    for case in CASES:
        original=[r for r in phase if r["case_id"]==case and r["pair"]=="A0/A3"]
        for rnd in [1,2,3]:
            old=next(r for r in original if int(r["round"])==rnd)
            for mode in ["p0","p1"]:
                overhead=[];online=[];compact=[]
                for layer in range(4):
                    suite=RAW/f"p01_{case}_L{layer}";rows=samples(suite)
                    on=statistics.mean(r["ms"] for r in rows if r["phase"]=="formal" and int(r["round"])==rnd and r["model"]==mode)
                    kr=samples(RAW/f"kernels_{case}_L{layer}");co=statistics.mean(r["ms"] for r in kr if r["phase"]=="formal" and r["model"]=="compact_cross_attention")
                    online.append(on);compact.append(co);overhead.append(on-co)
                budget.append({"case_id":case,"round":rnd,"mode":mode,"four_layer_online_cross_ms":sum(online),"four_layer_compact_cross_ms":sum(compact),"four_layer_selector_overhead_ms":sum(overhead),"phase_a_T_available_ms":float(old["T_available_ms"]),"phase_a_T_budget_10_ms":float(old["T_budget_10_ms"]),"diagnostic_net_available_ms":float(old["T_available_ms"])-sum(overhead),"diagnostic_net_budget_10_ms":float(old["T_budget_10_ms"])-sum(overhead),"not_integrated_e2e_not_phase_c":True})
    if budget:
        write_csv(OUT/"selector_budget_diagnostic.csv",budget)
        same_budget=[]
        for regime in regimes:
            for mode in ["p0","p1"]:
                b=next(r for r in budget if r["case_id"]==regime["case_id"] and r["round"]==regime["round"] and r["mode"]==mode)
                same_budget.append({"case_id":regime["case_id"],"round":regime["round"],"mode":mode,
                    "same_process_T_available_ms":regime["T_available_ms"],"same_process_T_budget_10_ms":regime["T_budget_10_ms"],
                    "four_layer_selector_overhead_ms":b["four_layer_selector_overhead_ms"],
                    "diagnostic_net_available_ms":regime["T_available_ms"]-b["four_layer_selector_overhead_ms"],
                    "diagnostic_net_budget_10_ms":regime["T_budget_10_ms"]-b["four_layer_selector_overhead_ms"],
                    "not_integrated_e2e_not_phase_c":True})
        write_csv(OUT/"same_process_selector_budget_diagnostic.csv",same_budget)
    failures=[r for r in validation if not r["exit_pass"] or r["app_error"] or r["bad_compare_lines"]]
    summary={"status":"PASS" if not failures else "FAIL","suites":len(validation),"raw_samples":len(allraw),"failures":failures,"phase_a_fail_unchanged":True,"module_sum_is_not_e2e":True,"independent_kernel_sum_is_not_combined":True,"same_process_pairs":len(regimes),"p0_p1_pairs":len(paired),"budget_rows":len(budget)}
    (OUT/"validation.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8");print(json.dumps(summary,indent=2))
    if failures:raise SystemExit(1)
if __name__=="__main__":main()
