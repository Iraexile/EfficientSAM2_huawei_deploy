"""Read device outputs only after an explicitly authorized device run."""
import argparse,csv,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
ap=argparse.ArgumentParser();ap.add_argument('--results',type=Path,required=True);args=ap.parse_args();rows=[]
for case in csv.DictReader((HERE/'case_manifest.csv').open()):
    p=args.results/(case['case']+'.gpu');ref=HERE/'cases'/(case['case']+'.expected')
    status='WAITING_DEVICE'
    if p.exists():status='PASS_BITWISE' if p.read_bytes()==ref.read_bytes() else 'FAIL_BITWISE'
    rows.append(dict(case=case['case'],status=status,output_sha256=hashlib.file_digest(p.open('rb'),'sha256').hexdigest() if p.exists() else ''))
with (args.results/'numeric_comparison.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
print({s:sum(r['status']==s for r in rows) for s in set(r['status'] for r in rows)})
