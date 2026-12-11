"""K-01 optional GPU dispatch audit and real Triton Dense Self-Attention experiment."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

# Private toolchain locations are supplied by the caller and are never archived.
TRITON_ROOT = Path(os.environ["K01_TRITON_ROOT"])
K01_CACHE = Path(os.environ.get("K01_TRITON_CACHE", ".k01_triton_cache"))
sys.path.insert(0, str(TRITON_ROOT))
os.environ["TRITON_CACHE_DIR"] = str(K01_CACHE)
os.environ["CC"] = str(TRITON_ROOT / "triton/runtime/tcc/tcc.exe")
os.environ["CUDA_PATH"] = str(TRITON_ROOT / "triton/backends/nvidia")
K01_CACHE.mkdir(parents=True, exist_ok=True)

import numpy as np
import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gpu_kernels import kv_major, query_major
from host_kernels import dense

CASES = (("dog", 0), ("dog", 2), ("dog", 3), ("kite-surf", 2), ("kite-surf", 3))


def dump(path, value):
    path.write_bytes((json.dumps(value, indent=2, allow_nan=False) + "\n").encode("utf-8"))


def write(path, rows):
    if not rows:
        path.write_bytes(b"status\nNOT_RUN\n")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader(); writer.writerows(rows)


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def check(observed, reference):
    delta = (observed-reference).abs()
    violations = delta > (1e-4 + 1e-4*reference.abs())
    return dict(max_abs=float(delta.max()), relative_l2=float((observed-reference).norm()/reference.norm()),
                violations=int(violations.sum()), nonfinite=int((~torch.isfinite(observed)).sum()),
                bitwise=torch.equal(observed, reference), passed=bool(not violations.any() and torch.isfinite(observed).all()))


def candidates(scan):
    # RTX 5070 Ti has 101376 B usable SMEM; d=256 makes larger live tiles fail.
    base = [dict(name="query_Bq16_Bk32", organization="query", bq=16, bk=32),
            dict(name="kv_Bq16_Bk32", organization="kv", bq=16, bk=32)]
    if scan:
        base = []
        for bq, bk in ((16,16),(16,32),(16,64),(32,16),(32,32),(64,16)):
            base.append(dict(name=f"query_Bq{bq}_Bk{bk}", organization="query", bq=bq, bk=bk))
        for bk in (16, 32, 64):
            base.append(dict(name=f"kv_Bq16_Bk{bk}", organization="kv", bq=16, bk=bk))
    return base


def execute(item, q, k, v):
    return query_major(q, k, v, item["bq"], item["bk"]) if item["organization"] == "query" else kv_major(q, k, v, item["bq"], item["bk"])


def timed(q, k, v, fn):
    torch.cuda.synchronize()
    begin = torch.cuda.Event(enable_timing=True); end = torch.cuda.Event(enable_timing=True)
    wall = time.perf_counter_ns(); begin.record()
    out = fn(q, k, v)
    end.record(); torch.cuda.synchronize()
    return out, begin.elapsed_time(end), (time.perf_counter_ns()-wall)/1e6


def profile_backend(q, k, v, name, backend):
    from torch.nn.attention import SDPBackend, sdpa_kernel
    record = dict(backend=name)
    try:
        with sdpa_kernel(backend):
            out = sdpa(q, k, v, dropout_p=0)
            torch.cuda.synchronize()
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as prof:
                sdpa(q, k, v, dropout_p=0)
                torch.cuda.synchronize()
        record.update(status="PASS", output_nonfinite=int((~torch.isfinite(out)).sum()),
            kernels=[dict(name=e.key, count=e.count, device_time_total_us=e.device_time_total) for e in prof.key_averages() if e.device_time_total > 0 or "scaled_dot" in e.key or "attention" in e.key])
    except Exception as exc:
        record.update(status="FAIL", error=f"{type(exc).__name__}: {exc}")
    return record


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--private", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--scan", action="store_true")
    p.add_argument("--scan-summary", type=Path)
    args = p.parse_args(); args.out.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        dump(args.out/"summary.json", dict(status="NOT_RUN", reason="CUDA unavailable")); return
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    cases = CASES[1:2] if args.scan else CASES
    selected = candidates(args.scan)
    if args.scan_summary:
        stats = json.loads(args.scan_summary.read_text(encoding="utf-8"))["variant_stats"]
        valid = [r for r in stats if r.get("status") == "TIMED"]
        if valid:
            best = min(valid, key=lambda r: r["mean_candidate_wall_ms"])
            for item in candidates(True):
                if item["name"] == best["name"] and item["name"] not in [x["name"] for x in selected]:
                    selected.append(item)
    dump(args.out/"selection.json", dict(cases=[dict(video=v,frame=7,layer=l) for v,l in cases], variants=selected,
        hierarchical="NOT_RUN: no minimal reliable kernel-internal hierarchical implementation in K-01",
        selection="fixed representatives plus scan minimum; no positive result assumed"))
    timings=[]; numerical=[]; failures=[]; manifests=[]; dispatches=[]
    for video, layer in cases:
        source = args.private/f"{video}_F07_L{layer}.npz"
        data=np.load(source,allow_pickle=False)
        q=torch.from_numpy(data["q"]).contiguous().cuda(); k=torch.from_numpy(data["k"]).contiguous().cuda(); v=torch.from_numpy(data["v"]).contiguous().cuda()
        assert q.shape==k.shape==v.shape==(1,1,4096,256) and q.dtype==torch.float32
        manifests.append(dict(video=video,frame=7,layer=layer,file=source.name,bytes=source.stat().st_size,sha256=sha(source),source="CFA-02 real P1 post-RoPE capture; native B2 not included"))
        reference=dense(q,k,v)
        if video=="dog" and layer==2:
            from torch.nn.attention import SDPBackend
            for name,backend in (("DEFAULT",None),("FLASH",SDPBackend.FLASH_ATTENTION),("EFFICIENT",SDPBackend.EFFICIENT_ATTENTION),("MATH",SDPBackend.MATH)):
                if backend is None:
                    try:
                        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
                            out=sdpa(q,k,v,dropout_p=0); torch.cuda.synchronize()
                        dispatches.append(dict(backend=name,status="PASS",kernels=[dict(name=e.key,count=e.count,device_time_total_us=e.device_time_total) for e in prof.key_averages() if e.device_time_total>0 or "scaled_dot" in e.key or "attention" in e.key]))
                    except Exception as exc:
                        dispatches.append(dict(backend=name,status="FAIL",error=f"{type(exc).__name__}: {exc}"))
                else:
                    dispatches.append(profile_backend(q,k,v,name,backend))
        for item in selected:
            try:
                observed=execute(item,q,k,v); torch.cuda.synchronize()
                gate=check(observed,reference)
                numerical.append(dict(video=video,frame=7,layer=layer,**item,**gate))
                if not gate["passed"]:
                    failures.append(dict(**item,stage="numerical",reason=str(gate))); continue
                for _ in range(5):
                    execute(item,q,k,v); sdpa(q,k,v,dropout_p=0)
                torch.cuda.synchronize()
                for round_id in range(3):
                    for slot,variant in enumerate(("B0","candidate","candidate","B0")):
                        fn=(lambda a,b,c:sdpa(a,b,c,dropout_p=0)) if variant=="B0" else (lambda a,b,c:execute(item,a,b,c))
                        out,event_ms,wall_ms=timed(q,k,v,fn)
                        timings.append(dict(video=video,frame=7,layer=layer,name=item["name"],organization=item["organization"],bq=item["bq"],bk=item["bk"],round=round_id,slot=slot,variant=variant,event_ms=event_ms,wall_ms=wall_ms,observed=float(out.norm())))
                print("GPU",video,layer,item["name"],flush=True)
            except Exception as exc:
                reason=f"{type(exc).__name__}: {exc}"
                failures.append(dict(video=video,frame=7,layer=layer,**item,stage="compile_or_runtime",reason=reason))
                print("GPU_FAIL",video,layer,item["name"],reason,flush=True)
    dump(args.out/"dispatch.json",dict(torch=torch.__version__,device=torch.cuda.get_device_name(),capability=list(torch.cuda.get_device_capability()),tf32=False,records=dispatches,nvml="UNKNOWN: nvidia-smi NVML initialization failed; no power/temperature claims"))
    write(args.out/"numerical.csv",numerical); write(args.out/"timing.csv",timings); write(args.out/"failures.csv",failures)
    dump(args.out/"input_manifest.json",dict(cases=manifests,scope="P1 Replay, not native B2; no Output Projection in this kernel boundary"))
    summarize(args.out,failures)


def summarize(out,failures):
    path=out/"timing.csv"; result=[]
    if path.exists() and path.stat().st_size>20:
        rows=list(csv.DictReader(path.open(encoding="utf-8",newline="")))
        for name in dict.fromkeys(r["name"] for r in rows):
            subset=[r for r in rows if r["name"]==name]; pairs=[]
            for key in dict.fromkeys((r["video"],r["layer"],r["round"]) for r in subset):
                group=[r for r in subset if (r["video"],r["layer"],r["round"])==key]
                b0=np.mean([float(r["wall_ms"]) for r in group if r["variant"]=="B0"])
                cand=np.mean([float(r["wall_ms"]) for r in group if r["variant"]=="candidate"])
                pairs.append((b0,cand))
            b0=np.array([x[0] for x in pairs]); cand=np.array([x[1] for x in pairs]); first=subset[0]
            result.append(dict(name=name,organization=first["organization"],status="TIMED",n_pairs=len(pairs),mean_b0_wall_ms=float(b0.mean()),mean_candidate_wall_ms=float(cand.mean()),p50_candidate_wall_ms=float(np.quantile(cand,.5)),mean_delta_wall_ms=float((cand-b0).mean()),mean_reduction_pct=float((100*(1-cand/b0)).mean()),positive_pairs=int((cand<b0).sum())))
    dump(out/"summary.json",dict(variant_stats=result,failures=failures,hierarchical="NOT_RUN",boundary="GPU self-attention only; event and synchronized wall retained; no H2D in steady-state; no E2E"))
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    with torch.inference_mode(): main()
