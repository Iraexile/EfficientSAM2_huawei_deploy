from pathlib import Path
from collections import Counter, defaultdict
import csv, json

ROOT = Path(r'C:\Users\hp\EfficientSAM2')
OUT = ROOT / 'research_progress'
SOURCES = [
    'pc/structured_memory',
    'pc/structured_memory_v2',
    'pc/p4',
    'pc/edgescope_alignment',
]
ROOT_DOCS = [
    'STRUCTURED_MEMORY_ARCHITECTURE.md',
    'STRUCTURED_MEMORY_DATAFLOW_AUDIT.md',
    'STRUCTURED_MEMORY_EXPERIMENT_PLAN.md',
    'STRUCTURED_MEMORY_REVIEW_KIMI.md',
    'GPU_FINE_PROFILING_VALIDATION_REPORT.md',
    'GPU_PROFILING_CAPABILITY_AUDIT.md',
    'HISTORICAL_RESULTS_ERRATA.md',
    'PUBLIC_RELEASE_PLAN.md',
    'GITHUB_PUBLISH_AUDIT.md',
]
rows = []
for source in SOURCES:
    base = ROOT / source
    for path in base.rglob('*'):
        if path.is_file():
            try:
                size = path.stat().st_size
            except OSError:
                continue
            rel = path.relative_to(ROOT).as_posix()
            rows.append({'path': rel, 'bytes': size, 'suffix': path.suffix.lower(), 'source_root': source})
for rel in ROOT_DOCS:
    path = ROOT / rel
    if path.is_file():
        rows.append({'path': rel, 'bytes': path.stat().st_size, 'suffix': path.suffix.lower(), 'source_root': 'repository_root'})

with (OUT / 'phase_a_file_candidates.csv').open('w', encoding='utf-8-sig', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=['path','bytes','suffix','source_root'])
    writer.writeheader(); writer.writerows(sorted(rows, key=lambda r:r['path']))
summary = {}
for source in SOURCES + ['repository_root']:
    selected = [r for r in rows if r['source_root'] == source]
    exts = Counter(r['suffix'] or '<none>' for r in selected)
    sizes = Counter()
    for r in selected: sizes[r['suffix'] or '<none>'] += r['bytes']
    summary[source] = {
        'files': len(selected), 'bytes': sum(r['bytes'] for r in selected),
        'extensions': {k:{'files':v,'bytes':sizes[k]} for k,v in exts.most_common()},
        'largest': sorted(selected, key=lambda r:r['bytes'], reverse=True)[:20],
    }
(OUT / 'phase_a_inventory.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps({k:{'files':v['files'],'MiB':round(v['bytes']/1048576,2),'top_extensions':list(v['extensions'])[:15]} for k,v in summary.items()}, ensure_ascii=False, indent=2))
