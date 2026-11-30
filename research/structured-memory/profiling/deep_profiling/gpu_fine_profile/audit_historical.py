#!/usr/bin/env python3
"""Independent recomputation of historical gpu-suite host timing statistics.
Reads raw device logs and CSV, writes new audit artifacts only.
"""
from pathlib import Path
import csv, re, json, math
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'experiments/artifacts/gpu-suite/device-results'
OUT = ROOT / 'pc/structured_memory/gpu_fine_profile'
OUT.mkdir(parents=True, exist_ok=True)
OP = re.compile(r'GRAPH_OP index=(\d+) name=(\S+) type=(\S+) encode_ms=([^ ]+) submit_wait_ms=([^ ]+).*?path=(\S+)')
SUM = re.compile(r'GRAPH_SUMMARY .*?encode_ms=([^ ]+) submit_wait_ms=([^ ]+) readback_ms=([^ ]+) compare_save_ms=([^ ]+) diagnostic_wall_ms=([^ ]+)')
COMPARE = re.compile(r'GRAPH_COMPARE .*?maxabs=([^ ]+) rmse=([^ ]+) violations=(\d+) total=(\d+) nonfinite=(\d+)')

def parse_log(p):
    text = p.read_text(errors='replace')
    ops=[]
    for m in OP.finditer(text):
        ops.append(dict(index=int(m[1]), name=m[2], type=m[3], encode=float(m[4]),
                        wait=float(m[5]), path=m[6]))
    sm=SUM.search(text)
    summary=dict(zip(['encode','wait','readback','compare_save','wall'], map(float, sm.groups()))) if sm else {}
    cm=COMPARE.search(text)
    correctness=dict(zip(['maxabs','rmse','violations','total','nonfinite'],
                         [float(cm[1]),float(cm[2]),int(cm[3]),int(cm[4]),int(cm[5])])) if cm else {}
    return dict(path=str(p.relative_to(ROOT)), ops=ops, summary=summary, correctness=correctness,
                gpu='GRAPH_DEVICE name=Maleoon 920' in text,
                cpu_forward_calls=0 if 'cpu_forward_calls=0' in text else None)

logs=[]
for g in [f'memattn_k{i:02d}' for i in range(1,16)]+['memattn_steady']:
    logs.append((g, parse_log(BASE/'run1'/g/'graph-probe.txt')))
for g in ['memenc_binarize','memenc_sigmoid']:
    logs.append((g, parse_log(BASE/'isolated'/g/'retry2-graph-probe.txt')))

rows=[]
per_ops=[]
for graph,d in logs:
    groups=defaultdict(lambda:[0,0.,0.])
    for op in d['ops']:
        a=groups[op['type']];a[0]+=1;a[1]+=op['encode'];a[2]+=op['wait']
    for typ,(n,enc,wait) in groups.items():
        per_ops.append(dict(graph=graph,type=typ,dispatch_layers=n,encode_ms=enc,submit_wait_ms=wait,
                            path='metadata_alias' if typ in ('Split','Reshape') else 'VULKAN_FORWARD'))
    total=sum(x[2] for x in groups.values())
    sdpa=groups['SDPA'][2];gemm=groups['Gemm'][2]
    row=dict(graph=graph,total_submit_wait_ms=total,sdpa_ms=sdpa,gemm_ms=gemm,
             other_ms=total-sdpa-gemm,sdpa_pct=100*sdpa/total,gemm_pct=100*gemm/total,
             other_pct=100*(total-sdpa-gemm)/total,
             summary_wait_ms=d['summary'].get('wait'),sum_minus_summary_ms=total-d['summary'].get('wait',math.nan),
             strict_violations=d['correctness'].get('violations'),maxabs=d['correctness'].get('maxabs'),
             numerical_status=('PASS' if d['correctness'].get('violations')==0 else 'EXECUTED_NUMERIC_FAIL'),
             raw_log=d['path'])
    rows.append(row)

def scope(name, subset):
    tot=sum(r['total_submit_wait_ms'] for r in subset)
    sd=sum(r['sdpa_ms'] for r in subset);ge=sum(r['gemm_ms'] for r in subset)
    return dict(scope=name,graphs=len(subset),timing='HOST_SUBMIT_WAIT_SINGLE_DIAGNOSTIC_RUN',
                sdpa_ms=sd,gemm_ms=ge,total_ms=tot,sdpa_pct=100*sd/tot,gemm_pct=100*ge/tot,
                other_pct=100*(tot-sd-ge)/tot,sdpa_gemm_ratio=sd/ge,
                pass_graphs=sum(r['numerical_status']=='PASS' for r in subset),
                numeric_fail_graphs=sum(r['numerical_status']!='PASS' for r in subset))
mem=[r for r in rows if r['graph'].startswith('memattn_')]
scopes=[scope('18_completed_gpu_output_runs',rows),scope('16_memory_attention_graphs',mem)]
for n in ['memattn_k01','memattn_k07','memattn_steady']:
    scopes.append(scope(n,[r for r in mem if r['graph']==n]))

for name,data in [('audit_per_graph_host.csv',rows),('audit_per_operator_host.csv',per_ops),('audit_scopes_host.csv',scopes)]:
    with (OUT/name).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)

# Reconcile generated op csv with raw-log recomputation exactly at source rounding precision.
gen=list(csv.DictReader((ROOT/'experiments/logs/gpu_suite_op_profile.csv').open()))
genmap={(r['graph'],r['type'],r['path']):(int(r['count']),float(r['encode_ms']),float(r['submit_wait_ms'])) for r in gen}
diffs=[]
for r in per_ops:
    path='GPU_BUFFER_METADATA_ALIAS' if r['path']=='metadata_alias' else 'VULKAN_FORWARD'
    k=(r['graph'],r['type'],path)
    g=genmap.get(k)
    if not g: diffs.append(dict(key=k,error='missing_in_generated_csv'));continue
    if g[0]!=r['dispatch_layers'] or abs(g[1]-r['encode_ms'])>2e-6 or abs(g[2]-r['submit_wait_ms'])>2e-6:
        diffs.append(dict(key=k,raw=r,generated=g))
summary=dict(scopes=scopes,
             max_abs_graph_sum_minus_summary_ms=max(abs(r['sum_minus_summary_ms']) for r in rows),
             generated_csv_differences=diffs,
             notes=[
               'Submit/wait intervals are per-layer blocking host wall times, not GPU kernel timestamps.',
               'Readback, comparison/save, upload, model load and pipeline creation are excluded from operator percentages.',
               'Split and Reshape rows are metadata aliases with zero timing; no numerical GPU work is double counted.',
               'All 18 output-complete runs are included, including strict numerical failures; scopes report pass/fail counts.',
               '16 memattn graphs are 16 memory/object-pointer shape configurations, not 16 layers in one frame.'
             ])
(OUT/'audit_historical.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
print(json.dumps(summary,indent=2))
