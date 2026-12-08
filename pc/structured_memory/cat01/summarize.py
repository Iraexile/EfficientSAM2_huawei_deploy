"""Verify CAT-01 private capture hashes and summarize paired ABBA timing data."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import numpy as np

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
EVIDENCE=HERE/"evidence"
PRIVATE=Path(os.environ["CAT01_PRIVATE_ROOT"]).resolve() if "CAT01_PRIVATE_ROOT" in os.environ else None
CASES=json.loads((REPO/"pc/structured_memory/cat00/evidence/case_manifest.json").read_text())["cases"]

def file_sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(8*1024*1024),b""):h.update(block)
    return h.hexdigest()

def capture():
    if PRIVATE is None: raise RuntimeError("CAT01_PRIVATE_ROOT is required for capture verification")
    output=[]
    failures=[]
    for case in CASES:
        case_id=case["case_id"]
        base=PRIVATE/"cases"/case_id
        try:
            meta=json.loads((base/"meta.json").read_text())
            replay=base/"replay.npz"
            actual=file_sha(replay)
            assert actual==meta["replay_file_record"]["sha256"]
            assert replay.stat().st_size==meta["replay_file_record"]["bytes"]
            assert (case_id,meta["sequence"],meta["frame"],meta["layer"])==(case["case_id"],case["sequence"],case["frame"],case["layer"])
            assert len(meta["block_ids"])==128
            assert meta["shape_dtype"]["q_post"]["shape"]==[1,1,4096,256]
            assert meta["shape_dtype"]["output_ref"]["shape"]==[1,4096,256]
            assert all(entry["dtype"]=="float32" for entry in meta["shape_dtype"].values())
            output.append(meta)
        except Exception as exc:failures.append({"case_id":case_id,"error":repr(exc)})
    provenance=json.loads((HERE/"private"/"capture_manifest_dog.json").read_text())
    provenance["source_sha256"]={k.replace(chr(92),"/"):v for k,v in provenance["source_sha256"].items()}
    doc={"capture_provenance":{k:provenance[k] for k in ("checkpoint_sha256","cat00_manifest_sha256","source_sha256","torch","gpu","tf32_matmul")},
         "source_commit":"ef3b0755dd73475fe58a8f9646f7cbaa2aaedf7a",
         "expected_cases":72,"verified_cases":len(output),"failures":failures,
         "p0_ids_equal":sum(c["cat00_p0_ids_equal"] for c in output),
         "p0_ids_different":sum(not c["cat00_p0_ids_equal"] for c in output),
         "cases":output}
    (EVIDENCE/"capture_manifest.json").write_text(json.dumps(doc,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"verified":len(output),"failures":failures,
                      "p0_ids_different":doc["p0_ids_different"]}))

def stats(stage):
    path=EVIDENCE/f"{stage}_timings.csv"
    parts=sorted(EVIDENCE.glob(f"{stage}_part*_timings.csv"))
    if parts:
        combined=[]
        for part in parts:
            with part.open(newline="",encoding="utf-8") as f: combined.extend(csv.DictReader(f))
        with path.open("w",newline="",encoding="utf-8") as f:
            writer=csv.DictWriter(f,fieldnames=list(combined[0]));writer.writeheader();writer.writerows(combined)
        diagnostic=[]
        for part in sorted(EVIDENCE.glob(f"{stage}_part*_diagnostics.csv")):
            with part.open(newline="",encoding="utf-8") as f: diagnostic.extend(csv.DictReader(f))
        with (EVIDENCE/f"{stage}_diagnostics.csv").open("w",newline="",encoding="utf-8") as f:
            writer=csv.DictWriter(f,fieldnames=list(diagnostic[0]));writer.writeheader();writer.writerows(diagnostic)
    with path.open(newline="",encoding="utf-8") as f: rows=list(csv.DictReader(f))
    groups={}
    for r in rows:
        key=(r["case_id"],r["strategy"],int(r["round"]))
        groups.setdefault(key,[]).append(r)
    rounds=[]
    for (case_id,strategy,round_no),r in sorted(groups.items()):
        r.sort(key=lambda x:int(x["order"]))
        assert [(int(x["order"]),x["variant"]) for x in r]==[(0,"D"),(1,strategy),(2,strategy),(3,"D")]
        for metric in ("total_ms","kernel_ms","pack_ms","orchestration_ms"):
            d=(float(r[0][metric])+float(r[3][metric]))/2
            c=(float(r[1][metric])+float(r[2][metric]))/2
            rounds.append(dict(case_id=case_id,strategy=strategy,round=round_no,
                               metric=metric,dense=d,candidate=c,delta_ms=d-c,
                               speedup=d/c if c else math.nan))
    with (EVIDENCE/f"{stage}_paired_rounds.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rounds[0]));writer.writeheader();writer.writerows(rounds)
    metrics={}
    rng=np.random.default_rng(20261208)
    for strategy in sorted(set(x["strategy"] for x in rounds)):
        metrics[strategy]={}
        for metric in ("total_ms","kernel_ms","pack_ms","orchestration_ms"):
            subset=[x for x in rounds if x["strategy"]==strategy and x["metric"]==metric]
            cases=sorted(set(x["case_id"] for x in subset))
            case_deltas=[statistics.mean(x["delta_ms"] for x in subset if x["case_id"]==case) for case in cases]
            case_speedups=[statistics.mean(x["dense"] for x in subset if x["case_id"]==case)/
                           statistics.mean(x["candidate"] for x in subset if x["case_id"]==case) for case in cases]
            draws=[float(np.mean(rng.choice(case_deltas,len(case_deltas),replace=True))) for _ in range(10000)]
            draws.sort()
            metrics[strategy][metric]=dict(cases=len(cases),rounds=len(subset),
                mean_dense_ms=statistics.mean(x["dense"] for x in subset),
                mean_candidate_ms=statistics.mean(x["candidate"] for x in subset),
                p50_dense_ms=statistics.median(x["dense"] for x in subset),
                p50_candidate_ms=statistics.median(x["candidate"] for x in subset),
                p90_dense_ms=float(np.percentile([x["dense"] for x in subset],90)),
                p90_candidate_ms=float(np.percentile([x["candidate"] for x in subset],90)),
                mean_paired_delta_ms=statistics.mean(x["delta_ms"] for x in subset),
                case_macro_mean_delta_ms=statistics.mean(case_deltas),
                case_macro_mean_speedup=statistics.mean(case_speedups),
                case_macro_p50_speedup=statistics.median(case_speedups),
                case_macro_p90_speedup=float(np.percentile(case_speedups,90)),
                bootstrap_case_95ci_delta_ms=[draws[250],draws[9750]],
                case_deltas_ms=dict(zip(cases,case_deltas)),
                case_speedups=dict(zip(cases,case_speedups)))
    result={"stage":stage,"timing_rows":len(rows),"paired_round_rows":len(rounds),
            "independent_case_count":len(set(x["case_id"] for x in rounds)),
            "metrics":metrics,"ci_method":"10,000 case-resampled bootstrap draws; screening is a selected case set, not random population",
            "paired_unit":"ABBA round, D/C each averaged over two slots"}
    (EVIDENCE/f"{stage}_stats.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"stage":stage,"rows":len(rows),"cases":result["independent_case_count"],
                      "speedup":{s:v["total_ms"]["case_macro_mean_speedup"] for s,v in metrics.items()}}))
    plot_svg(stage,metrics)

def plot_svg(stage,metrics):
    styles={"Q":"#2b6cb0","KV":"#c05621","H":"#2f855a"}
    lines=['<svg xmlns="http://www.w3.org/2000/svg" width="1050" height="640" viewBox="0 0 1050 640">',
           '<rect width="100%" height="100%" fill="white"/>',
           f'<text x="40" y="40" font-size="22">CAT-01 {stage}: paired total speedup by case</text>',
           '<line x1="120" y1="320" x2="1000" y2="320" stroke="#444"/>',
           '<text x="18" y="326" font-size="13">1.00×</text>']
    for j,strategy in enumerate(("Q","KV","H")):
        if strategy not in metrics:continue
        cases=metrics[strategy]["total_ms"]["case_speedups"]
        for i,(case,value) in enumerate(cases.items()):
            x=130+i*70+j*18
            y=320-(value-1)*250
            y=max(60,min(560,y))
            lines.append(f'<circle cx="{x}" cy="{y:.1f}" r="6" fill="{styles[strategy]}"/>')
            if j==0:
                lines.append(f'<text x="{x}" y="600" font-size="9" transform="rotate(-45 {x} 600)">{case}</text>')
    for j,strategy in enumerate(("Q","KV","H")):
        lines.extend([f'<circle cx="{650+j*105}" cy="38" r="6" fill="{styles[strategy]}"/>',
                      f'<text x="{665+j*105}" y="43" font-size="14">{strategy}</text>'])
    lines.append('</svg>')
    (EVIDENCE/f"{stage}_speedup.svg").write_text("\n".join(lines)+"\n",encoding="utf-8")

if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("mode",choices=("capture","screen","full"))
    args=parser.parse_args()
    capture() if args.mode=="capture" else stats(args.mode)
