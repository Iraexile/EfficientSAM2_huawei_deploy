"""Create CAT-01 latency/throughput/workspace figure from raw evidence."""
import csv
import json
from pathlib import Path
import statistics

E=Path(__file__).resolve().parent/"evidence"
with (E/"screen_timings.csv").open(newline="",encoding="utf-8") as f: raw=list(csv.DictReader(f))
with (E/"workspace_probes.jsonl").open(encoding="utf-8-sig") as f: probes=[json.loads(x) for x in f if x.strip()]
assert len(raw)==864 and len(probes)==12
series={}
for name in ("D","Q","KV","H"):
    rows=[r for r in raw if r["variant"]==name]
    size=[p for p in probes if p["strategy"]==name]
    series[name]=dict(
        formal_rows=len(rows),
        mean_total_ms=statistics.mean(float(r["total_ms"]) for r in rows),
        mean_kernel_ms=statistics.mean(float(r["kernel_ms"]) for r in rows),
        mean_effective_qkpv_gflops_per_s=statistics.mean(float(r["logical_gflops"])*1000/float(r["total_ms"]) for r in rows),
        mean_kernel_qkpv_gflops_per_s=statistics.mean(float(r["logical_gflops"])*1000/float(r["kernel_ms"]) for r in rows),
        mean_sampled_peak_private_mib=statistics.mean(p["peak_sampled_private_bytes"]/2**20 for p in size),
        mean_sampled_private_delta_mib=statistics.mean(p["peak_private_delta_bytes"]/2**20 for p in size),
        workspace_cases=[p["case_id"] for p in size])
result={"full_attention_boundary":"preprojected Q/K/V through QK, softmax, PV, recent reconstruction and output projection",
        "logical_flops_per_case":float(raw[0]["logical_gflops"])*1e9,
        "effective_gflops_note":"Logical QK+PV FLOPs / measured total wall time; excludes exp/reduction/output-projection FLOPs from numerator",
        "workspace_note":"Separate warmup then 1 ms sampled Windows process private commit peak, three smoke cases. Allocator/history and sampling make this a diagnostic, not exact operator workspace.",
        "series":series}
(E/"screen_performance_summary.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
colors={"D":"#334155","Q":"#2563eb","KV":"#c2410c","H":"#15803d"}
panels=[
    ("Full attention latency","ms",[(n,series[n]["mean_total_ms"]) for n in series],320),
    ("Effective QK/PV throughput","GFLOP/s",[(n,series[n]["mean_effective_qkpv_gflops_per_s"]) for n in series],350),
    ("Sampled process peak private commit","MiB",[(n,series[n]["mean_sampled_peak_private_mib"]) for n in series],3500)]
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="480" viewBox="0 0 1200 480">',
     '<rect width="1200" height="480" fill="white"/>',
     '<text x="28" y="32" font-family="Arial" font-size="20" fill="#111827">CAT-01 PC parallelism: formal timing and separate workspace diagnostic</text>']
for panel,(title,unit,values,scale) in enumerate(panels):
    left=25+panel*390
    svg.append(f'<text x="{left}" y="68" font-family="Arial" font-size="15" fill="#111827">{title}</text>')
    svg.append(f'<text x="{left}" y="88" font-family="Arial" font-size="12" fill="#475569">({unit})</text>')
    for i,(name,value) in enumerate(values):
        y=118+i*70
        width=min(290,value/scale*290)
        svg.append(f'<text x="{left}" y="{y+22}" font-family="Arial" font-size="14">{name}</text>')
        svg.append(f'<rect x="{left+35}" y="{y+5}" width="{width:.1f}" height="26" fill="{colors[name]}"/>')
        svg.append(f'<text x="{left+42+width:.1f}" y="{y+24}" font-family="Arial" font-size="12">{value:.1f}</text>')
    if panel==2:
        svg.append(f'<text x="{left}" y="425" font-family="Arial" font-size="11" fill="#64748b">3 smoke cases; not exact operator workspace</text>')
svg.append('<text x="25" y="465" font-family="Arial" font-size="11" fill="#64748b">Latency and throughput: 12 cases, ABBA. Workspace: separate process sampler; no latency ranking from it.</text>')
svg.append('</svg>')
(E/"latency_throughput_workspace.svg").write_text("\n".join(svg)+"\n",encoding="utf-8")
print(json.dumps({n:{"total_ms":v["mean_total_ms"],"effective_gflops":v["mean_effective_qkpv_gflops_per_s"],
                     "sampled_private_mib":v["mean_sampled_peak_private_mib"]} for n,v in series.items()}))
