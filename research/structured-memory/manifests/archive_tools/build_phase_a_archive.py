from pathlib import Path
from collections import Counter
import csv, hashlib, json, os, re, shutil

ROOT = Path(r'C:\Users\hp\EfficientSAM2')
ARCHIVE = ROOT / '.archive_worktree' / 'research' / 'structured-memory'
MAX_BYTES = 25 * 1024 * 1024
ROOT_DOCS = [
    'STRUCTURED_MEMORY_ARCHITECTURE.md','STRUCTURED_MEMORY_DATAFLOW_AUDIT.md',
    'STRUCTURED_MEMORY_EXPERIMENT_PLAN.md','STRUCTURED_MEMORY_REVIEW_KIMI.md',
    'GPU_FINE_PROFILING_VALIDATION_REPORT.md','GPU_PROFILING_CAPABILITY_AUDIT.md',
    'HISTORICAL_RESULTS_ERRATA.md','PUBLIC_RELEASE_PLAN.md','GITHUB_PUBLISH_AUDIT.md',
]
ALLOWED = {'.md','.py','.csv','.json','.jsonl','.txt','.log','.err','.stderr','.comp','.spv',
           '.cpp','.h','.hpp','.c','.cc','.cmake','.sh','.ps1','.bat','.cmd','.svg','.png',
           '.jpg','.jpeg','.yaml','.yml','.param','.toml','.diff','.glsl','.vert','.frag'}
BINARY_OR_SENSITIVE = {'.npz','.npy','.bin','.onnx','.pt','.pth','.weights','.hap','.hsp','.so',
                       '.a','.dll','.exe','.lib','.o','.obj','.pyc','.pyd','.zip','.7z','.rar',
                       '.gpu','.gpu.txt','.cpu','.expected','.caffemodel'}
SECRET_PATTERNS = [
    ('private_key', re.compile(rb'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----')),
    ('github_token', re.compile(rb'\b(?:ghp|github_pat|gho|ghu|ghs|ghr)_[A-Za-z0-9_]{20,}\b')),
    ('generic_api_token', re.compile(rb'\b(?:sk|ak)-[A-Za-z0-9_-]{24,}\b')),
    ('wifi_metadata', re.compile(rb'(?:SSID|BSSID|WifiSsid|WifiBssid)', re.I)),
]

def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()

def mapping(rel):
    if rel.startswith('pc/structured_memory/flash_attention/'):
        return 'profiling/P3_1/' + rel[len('pc/structured_memory/flash_attention/'):], 'Profiling / P3–P3.1'
    if rel.startswith('pc/structured_memory/gpu_fine_profile/'):
        return 'profiling/deep_profiling/gpu_fine_profile/' + rel[len('pc/structured_memory/gpu_fine_profile/'):], 'Profiling / deep profiling'
    if rel.startswith('pc/structured_memory/'):
        return 'V1/' + rel[len('pc/structured_memory/'):], 'Structured Memory V1'
    if rel.startswith('pc/structured_memory_v2/'):
        return 'V2_CASM/' + rel[len('pc/structured_memory_v2/'):], 'Structured Memory V2 / CASM'
    if rel.startswith('pc/p4/checkpoint2/'):
        return 'profiling/P4_B/' + rel[len('pc/p4/checkpoint2/'):], 'Profiling / P4 checkpoint 2'
    if rel.startswith('pc/p4/'):
        return 'profiling/P4_A/' + rel[len('pc/p4/'):], 'Profiling / P4 checkpoint 1'
    if rel.startswith('pc/edgescope_alignment/'):
        return 'profiling/deep_profiling/edgescope_alignment/' + rel[len('pc/edgescope_alignment/'):], 'Profiling / audit and QK preflight'
    if rel.startswith('STRUCTURED_MEMORY_'):
        return 'V1/design/' + Path(rel).name, 'Structured Memory V1 / design'
    return 'profiling/deep_profiling/repository_documents/' + Path(rel).name, 'Profiling / repository documents'

def exclusion_reason(rel, path):
    low = rel.lower()
    parts = Path(low).parts
    if any(p in {'__pycache__','.qa_deps','plot_deps','.git'} for p in parts): return 'dependency or cache directory'
    if 'ncnn_benchmark_install' in parts: return 'third-party installation tree'
    if any(p.startswith('build') or p in {'ncnn_build','ncnn_build_debug'} for p in parts): return 'build output; reproducible from source'
    if any(p in {'ncnn_src','ncnn_source_20261020'} for p in parts):
        name = path.name
        if name in {'sdpa_vulkan.cpp','sdpa_cross.comp','sdpa_cross_cm.comp','sdpa_cross.comp.hex.h','sdpa_cross_cm.comp.hex.h','gpu.cpp'}:
            return None
        return 'unmodified or nonessential third-party source tree; modified SDPA sources explicitly allowlisted'
    if 'device_hilog' in path.name.lower() or 'hilog' in path.name.lower() or 'crash' in path.name.lower() and path.suffix.lower() in {'.log','.txt'}:
        return 'full device/system log may contain private or device-identifying data'
    if 'screenshot' in path.name.lower() or 'screen_capture' in path.name.lower(): return 'screen capture may expose private data'
    if path.suffix.lower() in BINARY_OR_SENSITIVE: return 'binary tensor, model, package, executable, recovery archive or raw device output excluded from public archive'
    if path.suffix.lower() not in ALLOWED: return 'file type outside public reproducibility allowlist'
    if path.stat().st_size > MAX_BYTES: return 'exceeds 25 MiB per-file public archive limit'
    return None

def write_csv(path, fields, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)

if ARCHIVE.exists(): shutil.rmtree(ARCHIVE)
ARCHIVE.mkdir(parents=True)
source_paths = []
for base in ['pc/structured_memory','pc/structured_memory_v2','pc/p4','pc/edgescope_alignment']:
    source_paths.extend(p for p in (ROOT/base).rglob('*') if p.is_file())
source_paths.extend(ROOT/p for p in ROOT_DOCS if (ROOT/p).is_file())

included, excluded, secret_hits = [], [], []
for src in sorted(set(source_paths), key=lambda p:p.as_posix()):
    rel = src.relative_to(ROOT).as_posix()
    reason = exclusion_reason(rel, src)
    if reason:
        excluded.append({'original_path':rel,'bytes':src.stat().st_size,'sha256':sha256(src) if src.stat().st_size <= MAX_BYTES else 'not_computed_large_file','reason':reason})
        continue
    findings=[]
    if src.suffix.lower() not in {'.png','.jpg','.jpeg','.spv'}:
        data=src.read_bytes()
        for label, pattern in SECRET_PATTERNS:
            if pattern.search(data): findings.append(label)
    if findings:
        excluded.append({'original_path':rel,'bytes':src.stat().st_size,'sha256':sha256(src),'reason':'sensitive-information preflight: '+','.join(findings)})
        secret_hits.append((rel,findings)); continue
    target_rel, category = mapping(rel)
    included.append({'original_path':rel,'archive_path':target_rel,'category':category,'bytes':src.stat().st_size,'sha256':sha256(src)})

for row in included:
    dst=ARCHIVE/row['archive_path']; dst.parent.mkdir(parents=True,exist_ok=True)
    if dst.exists(): raise RuntimeError('duplicate archive destination: '+str(dst))
    shutil.copy2(ROOT/row['original_path'],dst)

manifests=ARCHIVE/'manifests'; manifests.mkdir(exist_ok=True)
write_csv(manifests/'FILE_INDEX.csv',['original_path','archive_path','category','bytes','sha256'],included)
write_csv(manifests/'EXCLUDED_FILES.csv',['original_path','bytes','sha256','reason'],excluded)
summary={'included_files':len(included),'included_bytes':sum(r['bytes'] for r in included),'excluded_files':len(excluded),
         'excluded_bytes':sum(r['bytes'] for r in excluded),'sensitive_preflight_exclusions':len(secret_hits),
         'categories':dict(Counter(r['category'] for r in included)),'per_file_limit_bytes':MAX_BYTES,
         'original_roots':['pc/structured_memory','pc/structured_memory_v2','pc/p4','pc/edgescope_alignment']+ROOT_DOCS}
(manifests/'ARCHIVE_STATS.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
(ROOT/'research_progress'/'phase_a_copy_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(summary,ensure_ascii=False,indent=2))
print('SENSITIVE:',secret_hits)
