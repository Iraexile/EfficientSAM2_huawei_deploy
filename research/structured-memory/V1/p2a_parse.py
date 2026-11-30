#!/usr/bin/env python3
"""Parse p2a_report.txt into summary tables (CSV + markdown)."""
import re, sys, csv, json
from collections import defaultdict

path = sys.argv[1] if len(sys.argv) > 1 else 'pc/device_results/p2a_report.txt'
lines = open(path, encoding='utf-8', errors='replace').read().splitlines()

recs = []
cur = None
for ln in lines:
    ln = ln.strip()
    if ln.startswith('RESULT '):
        kv = dict(p.split('=', 1) for p in ln.split()[1:] if '=' in p)
        cur = dict(kv)
        recs.append(cur)
    elif cur is not None and ln.startswith('P50 '):
        for p in ln.split()[1:]:
            if '=' not in p:
                continue
            k, v = p.split('=')
            cur['p50_' + k] = float(v)
    elif cur is not None and ln.startswith('P90 '):
        for p in ln.split()[1:]:
            if '=' not in p:
                continue
            k, v = p.split('=')
            cur['p90_' + k] = float(v)
    elif cur is not None and ln.startswith('COUNTERS '):
        for p in ln.split()[1:]:
            k, v = p.split('=')
            cur['c_' + k] = int(v)
    elif cur is not None and ln.startswith('EFF '):
        cur['eff'] = float(ln.split()[1].split('=')[1])

print(f'parsed {len(recs)} RESULT blocks')

# split natural vs matched
nat = [r for r in recs if r['tag'] != 'case']
mat = [r for r in recs if r['tag'] == 'case']

# natural: aggregate by (candidate, mode, sched) over 12 cases (3 frames x 4 layers)
def agg(rows):
    # median of p50s etc, plus sums
    import statistics as st
    out = {}
    for k in ['p50_encode', 'p50_submit', 'p50_wait', 'p50_gpu_ts',
              'p90_encode', 'p90_submit', 'p90_wait', 'p90_gpu_ts']:
        out[k] = st.median(r[k] for r in rows)
    out['read_MB_sum'] = sum(float(r['read_MB']) for r in rows)
    out['eff_med'] = st.median(r['eff'] for r in rows)
    out['n'] = len(rows)
    return out

groups = defaultdict(list)
for r in nat:
    cand = re.sub(r'_f\d+_l\d$', '', r['tag'])
    groups[(cand, r['mode'], r['sched'])].append(r)

print('\n== NATURAL LOAD (median over 12 cases per group) ==')
hdr = ['candidate', 'mode', 'sched', 'n', 'read_MB_sum',
       'p50_encode', 'p50_submit', 'p50_wait', 'p50_gpu_ts',
       'p90_gpu_ts', 'eff_MB/gpu_ms']
print(('\t'.join(hdr)))
rows_out = []
for (cand, mode, sched), rows in sorted(groups.items()):
    a = agg(rows)
    line = [cand, mode, sched, a['n'], f"{a['read_MB_sum']:.1f}",
            f"{a['p50_encode']:.4f}", f"{a['p50_submit']:.4f}",
            f"{a['p50_wait']:.4f}", f"{a['p50_gpu_ts']:.4f}",
            f"{a['p90_gpu_ts']:.4f}", f"{a['eff_med']:.2f}"]
    rows_out.append(line)
    print('\t'.join(str(x) for x in line))

# per-case detail for the report appendix
print('\n== PER-CASE (sched=per, P50 gpu_ms gather vs pack) ==')
print('case\tgather_gpu\tpack_gpu\tgather_wait\tpack_wait\tg_MB\tp_MB\tg_eff\tp_eff')
case_g, case_p = {}, {}
for r in nat:
    if r['sched'] != 'per':
        continue
    d = case_g if r['mode'] == 'gather' else case_p
    d[r['tag']] = r
for tag in sorted(case_g):
    g, p = case_g[tag], case_p.get(tag)
    if not p:
        continue
    print(f"{tag}\t{g['p50_gpu_ts']:.4f}\t{p['p50_gpu_ts']:.4f}\t{g['p50_wait']:.4f}\t{p['p50_wait']:.4f}"
          f"\t{g['read_MB']}\t{p['read_MB']}\t{g['eff']:.2f}\t{p['eff']:.2f}")

# matched (size-matched microbenchmark)
print('\n== MATCHED (equal logical bytes, synthetic indices) ==')
print('ntok\tmode\tsched\tunits\tread_MB\tp50_gpu\tp90_gpu\tp50_wait\teff')
for r in mat:
    print(f"{r['units'] if r['mode']=='gather' else int(r['units'])*16}\t{r['mode']}\t{r['sched']}"
          f"\t{r['units']}\t{r['read_MB']}\t{r['p50_gpu_ts']:.4f}\t{r['p90_gpu_ts']:.4f}"
          f"\t{r['p50_wait']:.4f}\t{r['eff']:.2f}")

# scheduling counters sanity
print('\n== COUNTERS sample (per vs batch, first case) ==')
for r in recs[:8]:
    print(r['tag'], r['mode'], r['sched'],
          'disp=', r.get('c_dispatches'), 'cmdbuf=', r.get('c_cmd_buffers'),
          'submits=', r.get('c_submits'), 'fences=', r.get('c_fences'),
          'binds=', r.get('c_pipeline_binds'), 'desc_upd=', r.get('c_descriptor_updates'))
