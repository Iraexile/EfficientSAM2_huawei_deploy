import hashlib,json
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];PARENT=HERE.parent
def digest(p):return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def main():
    check=json.loads((HERE/'results/verification.json').read_text());assert check['cases']==32 and check['status']=='PASS'
    precision=json.loads((HERE/'results/storage_precision.json').read_text());assert precision['native_vs_cuda_non_nan_mismatches']==0 and precision['native_vs_cuda_nan_mismatches']==0 and precision['exhaustive_unpack_patterns']==65536
    original=json.loads((PARENT/'assets_sha256.json').read_text());verified=0
    for rel,info in original.items():
        if '/vendor/' in rel or '/checkpoints/' in rel:assert digest(ROOT/rel)==info['sha256'];verified+=1
    manifest={}
    for p in HERE.rglob('*'):
        if p.is_file() and p.name!='delivery_sha256.json' and 'CMakeFiles' not in p.parts:
            manifest[p.relative_to(ROOT).as_posix()]=dict(sha256=digest(p),bytes=p.stat().st_size)
    extra=['SM4A_NATIVE_IMPLEMENTATION_REPORT.md','SM4A_BACKEND_READINESS_AUDIT.md','SM4B_VULKAN_IMPLEMENTATION_PLAN.md']
    for name in extra:
        p=PARENT/name;manifest[p.relative_to(ROOT).as_posix()]=dict(sha256=digest(p),bytes=p.stat().st_size)
    for p in [PARENT/'sm3b_results/canonical_positions.npz',ROOT/'experiments/native/gpu_graph.cpp',ROOT/'entry/src/main/cpp/CMakeLists.txt']:
        manifest[p.relative_to(ROOT).as_posix()]=dict(sha256=digest(p),bytes=p.stat().st_size)
    (HERE/'results/delivery_sha256.json').write_text(json.dumps(manifest,indent=2))
    print('PASS verified original vendor/weight assets',verified,'hashed delivery files',len(manifest))
if __name__=='__main__':main()
