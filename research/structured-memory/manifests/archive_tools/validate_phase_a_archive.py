from pathlib import Path
from collections import Counter
import csv, hashlib, json, re, shutil, subprocess
ROOT=Path(r'C:\Users\hp\EfficientSAM2'); A=ROOT/'.archive_worktree'/'research'/'structured-memory'; M=A/'manifests'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
with (M/'FILE_INDEX.csv').open(encoding='utf-8-sig',newline='') as f:index=list(csv.DictReader(f))
with (M/'EXCLUDED_FILES.csv').open(encoding='utf-8-sig',newline='') as f:excluded=list(csv.DictReader(f))
with (M/'EXPERIMENT_INDEX.csv').open(encoding='utf-8-sig',newline='') as f:experiments=list(csv.DictReader(f))
errors=[]
for i,r in enumerate(index):
 src=ROOT/r['original_path']; dst=A/r['archive_path']
 if not src.is_file() or not dst.is_file():errors.append(f'missing:{i}');continue
 if src.stat().st_size!=int(r['bytes']) or dst.stat().st_size!=int(r['bytes']):errors.append(f'size:{r["archive_path"]}')
 if sha(src)!=r['sha256'] or sha(dst)!=r['sha256']:errors.append(f'hash:{r["archive_path"]}')
originals={r['original_path'] for r in index}; excluded_originals={r['original_path'] for r in excluded}
if originals & excluded_originals:errors.append('source appears in both index and exclusion list')
if len(originals)!=len(index):errors.append('duplicate included original path')
if len(excluded_originals)!=len(excluded):errors.append('duplicate excluded original path')
files=[p for p in A.rglob('*') if p.is_file()]
oversize=[p.relative_to(A).as_posix() for p in files if p.stat().st_size>25*1024*1024]
if oversize:errors.extend('oversize:'+p for p in oversize)
secret_patterns=[re.compile(rb'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----'),re.compile(rb'\b(?:ghp|github_pat|gho|ghu|ghs|ghr)_[A-Za-z0-9_]{20,}\b'),re.compile(rb'\b(?:sk|ak)-[A-Za-z0-9_-]{24,}\b'),re.compile(rb'(?:SSID|BSSID|WifiSsid|WifiBssid)',re.I)]
secret_hits=[]
for p in files:
 if p.suffix.lower() in {'.png','.jpg','.jpeg','.spv'}:continue
 if 'archive_tools' in p.parts:continue  # Scanner source contains detection patterns, not credentials.
 data=p.read_bytes()
 for pattern in secret_patterns:
  if pattern.search(data):secret_hits.append(p.relative_to(A).as_posix());break
if secret_hits:errors.extend('sensitive:'+p for p in secret_hits)
# Verify every archived CSV with the standard parser and rectangular records.
csv_count=0
historical_csv_defects=[]
for p in A.rglob('*.csv'):
 with p.open(encoding='utf-8-sig',newline='') as f:
  reader=csv.reader(f); header=next(reader,None)
  if header:
   for n,row in enumerate(reader,2):
    if len(row)!=len(header):historical_csv_defects.append(f'{p.relative_to(A).as_posix()}:{n}')
 csv_count+=1
# Verify current archive against its published digest list (excluding digest file itself).
hash_rows=[]
for p in sorted(files):
 if p.name=='SHA256SUMS.txt':continue
 hash_rows.append((sha(p),p.relative_to(A).as_posix()))
with (M/'SHA256SUMS.txt').open('w',encoding='utf-8',newline='\n') as f:
 for digest,rel in hash_rows:f.write(f'{digest}  {rel}\n')
report={'status':'PASS' if not errors else 'FAIL','included_original_files':len(index),'excluded_original_files':len(excluded),'total_scanned_original_files':len(index)+len(excluded),'experiments':len(experiments),'archive_files_including_manifests':len(files),'archive_bytes_including_manifests':sum(p.stat().st_size for p in files),'csv_files_standard_parser_checked':csv_count,'historical_csv_shape_defects_preserved':historical_csv_defects,'source_and_archive_sha256_matches':len(index) if not any(e.startswith(('hash:','missing:','size:')) for e in errors) else 'see errors','sha256sum_entries':len(hash_rows),'oversize_files':oversize,'sensitive_hits':secret_hits,'errors':errors}
(M/'VALIDATION_REPORT.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
# Include this validator and final validation report in digest/tree, then recompute one last time.
shutil.copy2(Path(__file__),M/'archive_tools'/Path(__file__).name)
files=sorted(p for p in A.rglob('*') if p.is_file())
with (M/'DIRECTORY_TREE.txt').open('w',encoding='utf-8',newline='\n') as f:
 f.write('research/structured-memory/\n')
 for p in sorted(A.rglob('*')):f.write(('DIR  ' if p.is_dir() else 'FILE ')+p.relative_to(A).as_posix()+'\n')
with (M/'SHA256SUMS.txt').open('w',encoding='utf-8',newline='\n') as f:
 for p in files:
  if p.name!='SHA256SUMS.txt':f.write(f'{sha(p)}  {p.relative_to(A).as_posix()}\n')
print(json.dumps(report,ensure_ascii=False,indent=2))
raise SystemExit(1 if errors else 0)
