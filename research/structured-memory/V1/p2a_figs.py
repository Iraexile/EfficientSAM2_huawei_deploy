#!/usr/bin/env python3
"""Generate P2-A figures from p2a_report.txt."""
import re, sys, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

path = 'pc/device_results/p2a_report.txt'
outdir = 'pc/structured_memory/p2a/figs'
os.makedirs(outdir, exist_ok=True)

lines = open(path, encoding='utf-8', errors='replace').read().splitlines()
recs, cur = [], None
for ln in lines:
    ln = ln.strip()
    if ln.startswith('RESULT '):
        cur = dict(p.split('=', 1) for p in ln.split()[1:] if '=' in p)
        recs.append(cur)
    elif cur and ln.startswith('P50 '):
        for p in ln.split()[1:]:
            if '=' in p:
                k, v = p.split('='); cur['p50_' + k] = float(v)
    elif cur and ln.startswith('P90 '):
        for p in ln.split()[1:]:
            if '=' in p:
                k, v = p.split('='); cur['p90_' + k] = float(v)

nat = [r for r in recs if r['tag'] != 'case']
mat = [r for r in recs if r['tag'] == 'case']
cands = ['w4thr01_topk', 'w4thr01_mtp', 'w8anyhit_mtp']

# ---- Fig 1: natural load per-case gpu_ts (sched=per), gather vs pack ----
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=False)
for ax, cand in zip(axes, cands):
    rows = [r for r in nat if r['tag'].startswith(cand) and r['sched'] == 'per']
    cases = sorted(set(r['tag'] for r in rows))
    g = [next(r for r in rows if r['tag'] == c and r['mode'] == 'gather')['p50_gpu_ts'] for c in cases]
    p = [next(r for r in rows if r['tag'] == c and r['mode'] == 'pack')['p50_gpu_ts'] for c in cases]
    x = np.arange(len(cases))
    ax.bar(x - 0.2, g, 0.4, label='gather (orig SMR)', color='#4C78A8')
    ax.bar(x + 0.2, p, 0.4, label='window pack', color='#F58518')
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace(cand + '_', '') for c in cases], rotation=90, fontsize=7)
    ax.set_title(cand, fontsize=10)
    ax.set_ylabel('P50 GPU kernel time (ms)' if cand == cands[0] else '')
    ax.grid(axis='y', alpha=0.3)
axes[0].legend(fontsize=8)
fig.suptitle('Natural load: real SMR selections, per-layer GPU kernel time (Maleoon 920)', fontsize=11)
fig.tight_layout()
fig.savefig(f'{outdir}/fig1_natural_gpu.png', dpi=150)
plt.close(fig)

# ---- Fig 2: natural load, bytes vs gpu time (efficiency view, sched=per) ----
fig, ax = plt.subplots(figsize=(6.5, 4.5))
mk = {'gather': ('o', '#4C78A8'), 'pack': ('s', '#F58518')}
for cand, ls in zip(cands, ['-', '--', ':']):
    for mode in ['gather', 'pack']:
        rows = [r for r in nat if r['tag'].startswith(cand) and r['sched'] == 'per' and r['mode'] == mode]
        xs = [float(r['read_MB']) for r in rows]
        ys = [r['p50_gpu_ts'] for r in rows]
        m, c = mk[mode]
        ax.scatter(xs, ys, marker=m, c=c, alpha=0.8, s=42,
                   label=f'{mode}' if cand == cands[0] else None)
        ax.plot(sorted(xs), [y for _, y in sorted(zip(xs, ys))], ls, color=c, alpha=0.4)
ax.set_xlabel('logical bytes read per layer (MB)')
ax.set_ylabel('P50 GPU kernel time (ms)')
ax.set_title('Kernel time scales with bytes moved;\nper-byte cost similar across access patterns')
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(f'{outdir}/fig2_bytes_vs_time.png', dpi=150)
plt.close(fig)

# ---- Fig 3: matched equal-bytes comparison ----
fig, ax = plt.subplots(figsize=(6.5, 4.5))
gm = [(float(r['read_MB']), r['p50_gpu_ts']) for r in mat if r['mode'] == 'gather']
pm = [(float(r['read_MB']), r['p50_gpu_ts']) for r in mat if r['mode'] == 'pack']
ax.scatter(*zip(*gm), marker='o', c='#4C78A8', s=55, label='gather (random 1KB tokens)')
ax.scatter(*zip(*pm), marker='s', c='#F58518', s=55, label='pack (random contiguous windows)')
for (x1, y1), (x2, y2) in zip(sorted(gm), sorted(pm)):
    ax.plot([x1, x2], [y1, y2], 'k-', alpha=0.15)
ax.set_xlabel('logical bytes read (MB, equal for paired points)')
ax.set_ylabel('P50 GPU kernel time (ms)')
ax.set_title('Size-matched diagnostic: equal bytes, different access granularity')
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(f'{outdir}/fig3_matched.png', dpi=150)
plt.close(fig)

# ---- Fig 4: scheduling overhead per vs batch (median over all 36 cases) ----
import statistics as st
modes = ['gather', 'pack']
fig, ax = plt.subplots(figsize=(7.5, 4.5))
labels, enc, sub, wt, gpu = [], [], [], [], []
for sched in ['per', 'batch']:
    for mode in modes:
        rows = [r for r in nat if r['sched'] == sched and r['mode'] == mode]
        labels.append(f'{mode}\n{sched}')
        enc.append(st.median(r['p50_encode'] for r in rows))
        sub.append(st.median(r['p50_submit'] for r in rows))
        wt.append(st.median(r['p50_wait'] for r in rows))
        gpu.append(st.median(r['p50_gpu_ts'] for r in rows))
x = np.arange(len(labels))
b1 = ax.bar(x, gpu, 0.55, label='GPU kernel (timestamp)', color='#54A24B')
b2 = ax.bar(x, wt, 0.55, bottom=gpu, label='CPU wait (fence)', color='#B279A2')
b3 = ax.bar(x, sub, 0.55, bottom=[g + w for g, w in zip(gpu, wt)], label='queue submit', color='#E45756')
b4 = ax.bar(x, enc, 0.55, bottom=[g + w + s for g, w, s in zip(gpu, wt, sub)], label='cmd encode', color='#72B7B2')
ax.set_xticks(x); ax.set_xticklabels(labels)
ax.set_ylabel('P50 time per iteration (ms)')
ax.set_title('Scheduling overhead: per-iteration submit+wait vs batched submission\n(stacked for inspection only — CPU-side and GPU-side times overlap, do not sum)')
ax.legend(fontsize=8)
ax.grid(axis='y', alpha=0.3)
fig.tight_layout()
fig.savefig(f'{outdir}/fig4_sched.png', dpi=150)
plt.close(fig)

print('figs written to', outdir)
