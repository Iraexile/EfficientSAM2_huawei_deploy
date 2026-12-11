"""K-01 CPU real-input numerical gates, mechanism scan and paired ABBA."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from host_kernels import dense, hierarchical, kv_major, query_major

CASES = (("dog", 0), ("dog", 2), ("dog", 3), ("kite-surf", 2), ("kite-surf", 3))


def dump(path, value):
    path.write_bytes((json.dumps(value, indent=2, allow_nan=False) + "\n").encode("utf-8"))


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader(); writer.writerows(rows)


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def check(observed, reference):
    delta = (observed - reference).abs()
    violations = delta > (1e-4 + 1e-4 * reference.abs())
    return dict(max_abs=float(delta.max()), relative_l2=float((observed-reference).norm()/reference.norm()),
                violations=int(violations.sum()), nonfinite=int((~torch.isfinite(observed)).sum()),
                bitwise=torch.equal(observed, reference), passed=bool(not violations.any() and torch.isfinite(observed).all()))


def variants(scan):
    result = [dict(name="dense", organization="explicit_dense", bq=4096, bk=4096, r=1),
              dict(name="query_Bq64_Bk512", organization="query", bq=64, bk=512, r=1),
              dict(name="kv_Bq64_Bk512", organization="kv", bq=64, bk=512, r=1),
              dict(name="hier_Bq64_Bk512_r4", organization="hierarchical", bq=64, bk=512, r=4)]
    if scan:
        result = [result[0]]
        for bq in (16, 32, 64, 128, 256):
            result.append(dict(name=f"query_Bq{bq}_Bk512", organization="query", bq=bq, bk=512, r=1))
        for bk in (16, 32, 64, 128, 256):
            result.append(dict(name=f"query_Bq64_Bk{bk}", organization="query", bq=64, bk=bk, r=1))
        for r in (1, 2, 4, 8, 16):
            result.append(dict(name=f"hier_Bq64_Bk512_r{r}", organization="hierarchical", bq=64, bk=512, r=r))
        for bk in (64, 128, 512):
            result.append(dict(name=f"kv_Bq64_Bk{bk}", organization="kv", bq=64, bk=bk, r=1))
    unique = []
    for item in result:
        if item["name"] not in [x["name"] for x in unique]:
            unique.append(item)
    return unique


def execute(item, q, k, v):
    if item["organization"] == "explicit_dense": return dense(q, k, v)
    if item["organization"] == "query": return query_major(q, k, v, item["bq"], item["bk"])
    if item["organization"] == "kv": return kv_major(q, k, v, item["bq"], item["bk"])
    return hierarchical(q, k, v, item["bq"], item["bk"], item["r"])


def accounting(item):
    n, d = 4096, 256
    bq, bk = item["bq"], item["bk"]
    nqt = (n + bq - 1) // bq; nkt = (n + bk - 1) // bk
    return dict(logical_flops=4*n*n*d, query_tiles=nqt, kv_tiles=nkt,
        padding_interactions=nqt*bq*nkt*bk-n*n,
        q_reads_bytes=n*d*4*nkt, kv_reads_bytes=2*n*d*4*nqt,
        qk_score_write_read_bytes=2*n*n*4,
        partial_z_write_read_bytes=(2*nkt*n*d*4 if item["organization"]=="kv" else 2*nkt*n*d*4),
        ml_state_write_read_bytes=(8*nkt*n if item["organization"]=="kv" else 8*nkt*n),
        semantics="logical algorithmic addresses, not physical DRAM/cache traffic; FP32 m/l/z")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--private", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--scan", action="store_true")
    p.add_argument("--scan-summary", type=Path)
    args = p.parse_args(); args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4); torch.set_num_interop_threads(1); torch.set_float32_matmul_precision("highest")
    cases = CASES[:1] if args.scan else CASES
    selected = variants(args.scan)
    if args.scan_summary:
        stats = json.loads(args.scan_summary.read_text())["variant_stats"]
        custom = [r for r in stats if r["organization"] not in ("explicit_dense", "sdpa")]
        best = min(custom, key=lambda r: r["mean_candidate_ms"])
        for item in variants(True):
            if item["name"] == best["name"] and item["name"] not in [x["name"] for x in selected]:
                selected.append(item)
    dump(args.out/"selection.json", dict(cases=[dict(video=v,frame=7,layer=l) for v,l in cases],
        variants=selected, selection="pre-registered representatives plus scan minimum; no positive result assumed"))
    timings=[]; numerical=[]; accounts=[]; manifests=[]
    for video, layer in cases:
        source = args.private/f"{video}_F07_L{layer}.npz"
        data = np.load(source, allow_pickle=False)
        q=torch.from_numpy(data["q"]).contiguous(); k=torch.from_numpy(data["k"]).contiguous(); v=torch.from_numpy(data["v"]).contiguous()
        assert q.shape==k.shape==v.shape==(1,1,4096,256) and q.dtype==torch.float32
        manifests.append(dict(video=video,frame=7,layer=layer,file=source.name,bytes=source.stat().st_size,sha256=sha(source),
            q_shape=list(q.shape),dtype=str(q.dtype),layout=stride_text(q),source="CFA-02 real P1 post-RoPE capture; native B2 not included"))
        reference=dense(q,k,v)
        if video=="dog" and layer==2:
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
                from torch.nn.functional import scaled_dot_product_attention as sdpa
                sdpa(q,k,v,dropout_p=0)
            dump(args.out/"dispatch.json",dict(torch=torch.__version__,threads=4,interop=1,
                operators=[dict(name=e.key,count=e.count,cpu_time_total_us=e.cpu_time_total) for e in prof.key_averages() if "scaled_dot" in e.key or "flash" in e.key]))
        for item in selected:
            observed=execute(item,q,k,v)
            gate=check(observed,reference)
            numerical.append(dict(video=video,frame=7,layer=layer,**item,**gate))
            accounts.append(dict(video=video,frame=7,layer=layer,name=item["name"],**accounting(item)))
            if not gate["passed"]:
                print("NUMERICAL_FAIL",video,layer,item["name"],gate,flush=True); continue
            # SDPA is the paired mature baseline. Explicit Dense is also timed as a candidate.
            from torch.nn.functional import scaled_dot_product_attention as sdpa
            execute(item,q,k,v); sdpa(q,k,v,dropout_p=0)
            for round_id in range(3):
                for slot,variant in enumerate(("B0","candidate","candidate","B0")):
                    start=time.perf_counter_ns()
                    out=sdpa(q,k,v,dropout_p=0) if variant=="B0" else execute(item,q,k,v)
                    ms=(time.perf_counter_ns()-start)/1e6
                    timings.append(dict(video=video,frame=7,layer=layer,name=item["name"],organization=item["organization"],
                        bq=item["bq"],bk=item["bk"],r=item["r"],round=round_id,slot=slot,variant=variant,ms=ms,
                        observed=float(out.norm())))
            print("CPU",video,layer,item["name"],flush=True)
    write(args.out/"numerical.csv",numerical); write(args.out/"timing.csv",timings); write(args.out/"accounting.csv",accounts)
    dump(args.out/"input_manifest.json",dict(cases=manifests,scope="P1 Replay, not native B2; no Output Projection in this kernel boundary"))
    summarize(args.out)


def stride_text(q):
    return f"shape={list(q.shape)},stride={list(q.stride())},contiguous={q.is_contiguous()}"


def summarize(out):
    rows=list(csv.DictReader((out/"timing.csv").open(encoding="utf-8",newline="")))
    result=[]
    for name in dict.fromkeys(r["name"] for r in rows):
        subset=[r for r in rows if r["name"]==name]
        pairs=[]
        for key in dict.fromkeys((r["video"],r["layer"],r["round"]) for r in subset):
            group=[r for r in subset if (r["video"],r["layer"],r["round"])==key]
            b0=np.mean([float(r["ms"]) for r in group if r["variant"]=="B0"])
            cand=np.mean([float(r["ms"]) for r in group if r["variant"]=="candidate"])
            pairs.append((b0,cand))
        b0=np.array([x[0] for x in pairs]); cand=np.array([x[1] for x in pairs])
        first=subset[0]
        result.append(dict(name=name,organization=first["organization"],n_pairs=len(pairs),mean_b0_ms=float(b0.mean()),
            mean_candidate_ms=float(cand.mean()),p50_candidate_ms=float(np.quantile(cand,.5)),
            mean_delta_ms=float((cand-b0).mean()),p50_delta_ms=float(np.quantile(cand-b0,.5)),
            mean_reduction_pct=float((100*(1-cand/b0)).mean()),positive_pairs=int((cand<b0).sum())))
    dump(out/"summary.json",dict(variant_stats=result,boundary="Host-orchestrated CPU proxy, not native kernel-internal scheduling; no E2E"))
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    with torch.inference_mode(): main()
