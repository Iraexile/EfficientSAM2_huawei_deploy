"""SM3-B delivery hashes, preserving SM3-A's delivery manifest."""
import hashlib,json
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];OUT=HERE/'sm3b_results'
names=['core.py','test_sm3b.py','prepare_sm3b_positions.py','sm3b_trace.py','sm3b_attention.py',
       'verify_sm3b.py','summarize_sm3b.py','finalize_sm3b.py','SM3B_IMPLEMENTATION_REPORT.md',
       'SM3C_ONLINE_PLAN.md','CASM_V2_SPEC.md']
files=[HERE/n for n in names]+[p for p in OUT.rglob('*') if p.is_file() and p.name!='delivery_sha256.json']
data={p.relative_to(ROOT).as_posix():dict(sha256=hashlib.file_digest(p.open('rb'),'sha256').hexdigest(),bytes=p.stat().st_size) for p in files}
source_names=['pc/vendor/Efficient-SAM2/sam2/modeling/position_encoding.py',
              'pc/vendor/Efficient-SAM2/sam2/modeling/memory_encoder.py',
              'pc/vendor/Efficient-SAM2/sam2/modeling/memory_attention.py',
              'pc/vendor/Efficient-SAM2/sam2/modeling/sam2_utils.py',
              'pc/structured_memory/p0_smr_trace.py','pc/structured_memory/p1_capture_layer_io.py']
for name in source_names:
    p=ROOT/name;data[name]=dict(sha256=hashlib.file_digest(p.open('rb'),'sha256').hexdigest(),bytes=p.stat().st_size)
(OUT/'delivery_sha256.json').write_text(json.dumps(data,indent=2))
print('SM3-B hashed delivery/source files:',len(data),'bytes:',sum(x['bytes'] for x in data.values()))
