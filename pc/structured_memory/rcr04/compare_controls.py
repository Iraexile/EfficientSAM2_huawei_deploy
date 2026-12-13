"""Compare actual device controls and preserve the first differences."""
import argparse,hashlib,json,re
from pathlib import Path
import numpy as np

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def compare(a,b,integer):
    dtype=np.int64 if integer else np.float32
    x,y=np.fromfile(a,dtype=dtype),np.fromfile(b,dtype=dtype)
    assert x.shape==y.shape,(a.name,x.shape,y.shape)
    bad=(x!=y) if integer else (~np.isfinite(x)|~np.isfinite(y)|(np.abs(x-y)>1e-4+1e-4*np.abs(x)))
    unequal=x!=y
    first=np.flatnonzero(bad)
    return dict(name=a.name,bytes=a.stat().st_size,sha256_a=digest(a),sha256_b=digest(b),
                nonidentical_values=int(unequal.sum()),outside=int(bad.sum()),
                first_outside=int(first[0]) if len(first) else None,
                max_abs=float(np.max(np.abs(x-y))),passed=not bool(bad.any()))
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--private",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--early-q75",action="store_true")
    p.add_argument("--candidate")
    a=p.parse_args()
    raw=a.private/"results/raw"
    left=raw/"control_A_f07"
    right=raw/(a.candidate or ("control_Q75_f07" if a.early_q75 else "control_Q100_f07"))
    files=sorted(left.glob("diag_*.bin"))
    if a.early_q75:files=[p for p in files if re.match(r"diag_F0[0-6]_",p.name)]
    assert len(files)>40
    assert all((right/p.name).is_file() for p in files)
    results=[compare(path,right/path.name,any(s in path.name for s in ("_ids","_token_ids")))
             for path in files]
    payload=dict(passed=all(r["passed"] for r in results),count=len(results),comparisons=results)
    a.out.write_text(json.dumps(payload,indent=2)+"\n",encoding="utf-8")
    print("CONTROL",payload["passed"],payload["count"])
    if not payload["passed"]:raise SystemExit(3)
if __name__=="__main__":main()
