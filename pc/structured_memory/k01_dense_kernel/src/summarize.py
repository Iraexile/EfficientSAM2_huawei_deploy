"""Derive public paired statistics and SHA-256 evidence manifest without private tensors."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def dump(path, value):
    path.write_bytes((json.dumps(value, indent=2, allow_nan=False)+"\n").encode("utf-8"))


def stats(path, device):
    rows=list(csv.DictReader(path.open(encoding="utf-8",newline="")))
    result=[]
    for name in dict.fromkeys(r["name"] for r in rows):
        subset=[r for r in rows if r["name"]==name]
        for case in dict.fromkeys((r["video"],r["layer"]) for r in subset):
            group=[r for r in subset if (r["video"],r["layer"])==case]
            pairs=[]; deltas=[]
            for rnd in sorted({int(r["round"]) for r in group}):
                one=[r for r in group if int(r["round"])==rnd]
                b=np.array([float(r["ms" if device=="cpu" else "wall_ms"]) for r in one if r["variant"]=="B0"])
                c=np.array([float(r["ms" if device=="cpu" else "wall_ms"]) for r in one if r["variant"]=="candidate"])
                pairs.append(dict(round=rnd,b0_mean_ms=float(b.mean()),candidate_mean_ms=float(c.mean()),delta_ms=float(c.mean()-b.mean()),reduction_pct=float(100*(1-c.mean()/b.mean()))))
                deltas.append(c.mean()-b.mean())
            result.append(dict(name=name,video=case[0],frame=7,layer=case[1],rounds=pairs,
                mean_delta_ms=float(np.mean(deltas)),sd_round_delta_ms=float(np.std(deltas,ddof=1)),positive_rounds=int(np.sum(np.array(deltas)<0))))
    return result


def main():
    p=argparse.ArgumentParser(); p.add_argument("--root",type=Path,required=True); args=p.parse_args()
    for device in ("cpu","gpu"):
        for phase in ("scan","formal"):
            folder=args.root/"results"/f"{device}_{phase}"
            if (folder/"timing.csv").exists():
                dump(folder/"paired_stats.json",stats(folder/"timing.csv",device))
            if device=="gpu" and (folder/"selection.json").exists():
                selection=json.loads((folder/"selection.json").read_text(encoding="utf-8"))
                accounts=[]
                for item in selection["variants"]:
                    n=4096; d=256; bq=item["bq"]; bk=item["bk"]; nqt=n//bq; nkt=n//bk
                    accounts.append(dict(name=item["name"],logical_flops=4*n*n*d,query_tiles=nqt,kv_tiles=nkt,padding_interactions=0,
                        q_reads_bytes=n*d*4*nkt,kv_reads_bytes=2*n*d*4*nqt,qk_score_write_read_bytes=2*n*n*4,
                        partial_z_write_read_bytes=2*nkt*n*d*4,ml_state_write_read_bytes=8*nkt*n,
                        semantics="logical algorithmic addresses, not physical DRAM/cache traffic; FP32 m/l/z"))
                with (folder/"accounting.csv").open("w",encoding="utf-8",newline="") as handle:
                    writer=csv.DictWriter(handle,fieldnames=list(accounts[0]),lineterminator="\n"); writer.writeheader(); writer.writerows(accounts)
    files=[]
    for path in sorted(args.root.rglob("*")):
        if path.is_file() and path.name!="MANIFEST.json":
            with path.open("rb") as handle: digest=hashlib.file_digest(handle,"sha256").hexdigest()
            files.append(dict(path=path.relative_to(args.root).as_posix(),bytes=path.stat().st_size,sha256=digest))
    dump(args.root/"MANIFEST.json",dict(schema="k01-public-evidence/v1",files=files,
        public_boundary="No Q/K/V tensors, model, dataset, credentials, or machine-local absolute paths. Input SHA-256 values identify private assets without publishing them."))
    print(f"manifest_files={len(files)}")


if __name__=="__main__": main()
