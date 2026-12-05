"""Strict B.1 completeness and evidence validation; never edits or filters raw samples."""
from pathlib import Path
import csv,json,re,hashlib
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;RAW=ROOT/"results/raw/b1/cpu";OUT=ROOT/"results/b1"
CASES=["bike_f07_o0","blackswan_f25_o0","dogsjump_f33_o2","cows_f52_o0"]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    expected={f"smoke_{c}" for c in CASES}|{f"kernels_{c}_L{l}" for c in CASES for l in range(4)}|{f"p01_{c}_L{l}" for c in CASES for l in range(4)}|{f"memory_{c}_L{l}_{m}" for c in CASES for l in range(4) for m in ["p0","p1"]}|{f"variability_{c}" for c in CASES}|{"modules_legacy","memory_management"}
    errors=[];evidence=[];pids={}
    for name in sorted(expected):
        d=RAW/name;p=d/"probe.txt";s=d/"samples.csv"
        if not p.is_file() or not s.is_file():errors.append(name+"/missing");continue
        text=p.read_text(encoding="utf-8",errors="replace");mark="MVP05_B1_MM_EXIT=0" if name=="memory_management" else "MVP05_B1_EXIT=0"
        if mark not in text:errors.append(name+"/exit")
        for line in text.splitlines():
            if "COMPARE " in line:
                if not re.search(r"violations=0(?:\s|$)",line) or not re.search(r"nonfinite=0(?:\s|$)",line):errors.append(name+"/float")
            if "COMPARE_INT" in line and "exact=1" not in line:errors.append(name+"/integer")
        if name.startswith("p01_") and "P0_P1_DIRECT" in text and re.search(r"P0_P1_DIRECT max_abs=\S+ violations=[1-9]",text):errors.append(name+"/p01_direct")
        if (d/"app_error.txt").exists():errors.append(name+"/app_error")
        rows=list(csv.DictReader(s.open(encoding="utf-8")));formal=sum(r["phase"]=="formal" for r in rows)
        wanted=56 if name.startswith("smoke_") else 240 if name.startswith("kernels_") else 120 if name.startswith(("p01_","variability_")) else 1 if name.startswith("memory_") and name!="memory_management" else 70 if name=="modules_legacy" else 150
        if formal!=wanted:errors.append(f"{name}/formal_{formal}!={wanted}")
        ids=set(re.findall(r"PID stage=\S+ pid=(\d+)",text));pids[name]=ids
        if name.startswith("memory_") and name!="memory_management" and len(ids)!=1:errors.append(name+"/pid_evidence")
        for path in [p,s]:evidence.append({"suite":name,"file":path.name,"bytes":path.stat().st_size,"sha256":sha(path)})
    for case in CASES:
        for layer in range(4):
            a=pids.get(f"memory_{case}_L{layer}_p0",set());b=pids.get(f"memory_{case}_L{layer}_p1",set())
            if a and b and a==b:errors.append(f"memory_{case}_L{layer}/not_fresh_process")
    with (OUT/"device_evidence_manifest.csv").open("w",newline="",encoding="utf-8") as f:w=csv.DictWriter(f,fieldnames=["suite","file","bytes","sha256"],lineterminator="\n");w.writeheader();w.writerows(evidence)
    result={"status":"PASS" if not errors else "FAIL","expected_suites":len(expected),"evidence_files":len(evidence),"errors":sorted(set(errors)),"phase_a_fail_unchanged":True,"raw_sample_filtering":False,"phase_c_entered":False}
    (OUT/"strict_validation.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8");print(json.dumps(result,indent=2))
    if errors:raise SystemExit(1)
if __name__=="__main__":main()
