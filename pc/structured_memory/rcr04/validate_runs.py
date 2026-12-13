"""Incrementally validate completed native clips without repeating inference."""
from pathlib import Path
import argparse,csv,hashlib,json
import numpy as np
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--private",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    checked=json.loads(a.out.read_text()) if a.out.exists() else {}
    for root in sorted((a.private/"results/raw").glob("profile_r*_s*_*")):
        if root.name in checked or not (root/"probe.txt").exists():continue
        probe=(root/"probe.txt").read_text(errors="replace")
        if "KVR02_VIDEO_EXIT=0" not in probe:continue
        paths=[root/f"diag_F{f:02d}_mask_logits.bin" for f in range(18)]
        if not all(path.exists() for path in paths):continue
        with (root/"samples.csv").open(newline="") as f:rows=list(csv.DictReader(f))
        assert [int(row["frame"]) for row in rows]==list(range(18)),root
        assert all(np.isfinite(float(v)) for row in rows for v in row.values()),root
        hashes={}
        for path in paths:
            raw=path.read_bytes()
            assert len(raw)==1024*1024*4 and np.isfinite(np.frombuffer(raw,dtype=np.float32)).all(),path
            hashes[path.name]=hashlib.sha256(raw).hexdigest()
        checked[root.name]=dict(frames=18,finite=True,mask_sha256=hashes)
    a.out.write_text(json.dumps(checked,indent=2)+"\n",encoding="utf-8")
    print("VALIDATED",len(checked),"complete clips")
if __name__=="__main__":main()
