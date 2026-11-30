"""Aggregate actual online operation costs, strictly split by consumption mode."""
from pathlib import Path
import csv,json,sys
import numpy as np
HERE=Path(__file__).resolve().parent;OUT=HERE/'sm3c_results'
def read(p):return list(csv.DictReader(p.open())) if p.exists() else []
def main():
    rows=[]
    for p in sorted(OUT.iterdir()):
        if not p.is_dir() or not (p/'summary.json').exists():continue
        meta=json.loads((p/'summary.json').read_text());cost=read(p/'read_cost.csv');timing=read(p/'timing.csv');migration=read(p/'migration.csv')
        r=dict(run=p.name,policy=meta['policy'],layout=meta['layout'],mode=meta['mode'],
            migration_count=len(migration),transaction_ms=sum(int(x['total_ns']) for x in migration)/1e6,
            sizing_ms=sum(int(x['sizing_ns']) for x in migration)/1e6,signature_ms=sum(int(x['signature_ns']) for x in migration)/1e6,
            index_ms=sum(int(x['index_ns']) for x in migration)/1e6,migration_copy_ms=sum(int(x['migration_ns']) for x in migration)/1e6,
            migration_bytes=sum(int(x['migrated_bytes']) for x in migration),read_ms=sum(int(x['read_ns']) for x in cost)/1e6,
            feature_read_bytes=sum(int(x['feature_read_bytes']) for x in cost),feature_copy_calls=sum(int(x['feature_copy_calls']) for x in cost),
            scope='PC CPU stages + synchronized transfers; baseline uninstrumented stages are not zero cost')
        for stage in ('position_cpu','host_to_gpu_sync','new_memory_gpu_to_host_insert'):
            rr=[x for x in timing if x['stage']==stage];r[stage+'_ms']=sum(int(x['ns']) for x in rr)/1e6;r[stage+'_bytes']=sum(int(x['bytes']) for x in rr)
        r['cpu_lifecycle_component_ms']=r['transaction_ms']+r['read_ms']+r['position_cpu_ms']
        if meta['layout']=='A_dense':
            r['signature_ms']=None;r['index_ms']=None  # A indexes exist; not timed by migration logger
            r['cpu_lifecycle_component_ms']=None
        if meta['layout']=='baseline':
            for key in list(r):
                if key.endswith('_ms') or key.endswith('_bytes') or key in ('feature_copy_calls','migration_count'):r[key]=None
        rows.append(r)
    with (OUT/'online_cost.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    sys.path.append('C:/Users/hp/AppData/Roaming/kimi-desktop/daimon-share/daimon/runtime/python/.venv/Lib/site-packages')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4),sharey=True)
    for ax,policy in zip(axes,('topk','mtp')):
        for layout in ('baseline','A_dense','B_union','E_gray'):
            rr=read(OUT/f'{policy}_{layout}_strict'/'ownership.csv')
            ax.plot([int(x['frame']) for x in rr],[(int(x['pool_payload'])+int(x['predictor_memory_bytes']))/2**20 for x in rr],label=layout)
        ax.set(title=policy,xlabel='Online prediction frame');ax.legend(fontsize=8)
    axes[0].set_ylabel('Memory feature payload MiB (not pool capacity/RSS)');fig.tight_layout();fig.savefig(OUT/'ownership_curve.png',dpi=160)
    print(json.dumps(rows,indent=2))
if __name__=='__main__':main()
