"""PC diagnostics, actual operation counts and lifecycle storage plots."""
import csv,json,sys
from pathlib import Path
import numpy as np
sys.path.append('C:/Users/hp/AppData/Roaming/kimi-desktop/daimon-share/daimon/runtime/python/.venv/Lib/site-packages')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent;OUT=HERE/'sm3b_results'
def read(n):return list(csv.DictReader((OUT/n).open()))
def main():
    accounts=read('memory_accounting.csv');cost=read('layout_read_cost.csv');migrations=read('migration_cost.csv');indices=read('index_overhead.csv');numeric=read('numeric_validation.csv');allocation=read('allocator_trace.csv')
    summary=[]
    layouts=['A_dense','B_union','D_binary','E_gray','F_independent']
    for p in ('topk','mtp'):
        for layout in layouts:
            rc=[r for r in cost if r['policy']==p and r['layout']==layout];mi=[r for r in migrations if r['policy']==p and r['layout']==layout];idx=[r for r in indices if r['policy']==p and r['layout']==layout];ac=[r for r in accounts if r['policy']==p and r['layout']==layout]
            row=dict(policy=p,layout=layout,preallocated_pool_bytes=16*2**20,
                peak_sampled_payload_bytes=max(sum(int(r['payload_bytes']) for r in ac if int(r['prediction'])==t) for t in range(1,18)),
                peak_sampled_occupied_bytes=max(sum(int(r['occupied_bytes']) for r in ac if int(r['prediction'])==t) for t in range(1,18)),
                peak_selection_bytes=max(int(r['selection_bytes']) for r in ac),
                max_observed_rss_bytes=max(int(r['rss_bytes']) for r in ac),
                process_peak_rss_bytes=max(int(r['process_peak_rss_bytes']) for r in ac),
                mean_index_bytes=float(np.mean([int(r['metadata_bytes']) for r in idx])),
                mean_strict_index_bytes=float(np.mean([int(r['strict_offset_bytes']) for r in idx])),
                mean_segment_index_bytes=float(np.mean([int(r['segment_bytes']) for r in idx])),
                cumulative_migrated_bytes=sum(int(r['migrated_bytes']) for r in mi),
                cumulative_migration_ms=sum(int(r['migration_ns']) for r in mi)/1e6,
                cumulative_signature_ms=sum(int(r['signature_build_ns']) for r in idx)/1e6,
                cumulative_index_ms=sum(int(r['index_build_ns']) for r in idx)/1e6,
                mean_transaction_ms=float(np.mean([int(r['total_ns']) for r in mi]))/1e6 if mi else 0)
            for mode in ('strict','segment','full'):
                subset=[r for r in rc if r['mode']==mode]
                row[mode+'_feature_copy_calls']=sum(int(r['feature_copy_calls']) for r in subset)
                row[mode+'_read_ms']=sum(int(r['read_ns']) for r in subset)/1e6
                row[mode+'_feature_read_bytes']=sum(int(r['feature_read_bytes']) for r in subset)
            ready=[r for r in allocation if r['policy']==p and r['layout']==layout and r['op']=='MIGRATION_READY']
            row['peak_live_payload_with_migration_bytes']=max([row['peak_sampled_payload_bytes']]+[int(r['live_payload_bytes']) for r in ready])
            row['peak_occupied_with_migration_bytes']=max([row['peak_sampled_occupied_bytes']]+[int(r['occupied_bytes']) for r in ready])
            row['peak_payload_including_migration_temporary_bytes']=max([row['peak_sampled_payload_bytes']]+[int(r['live_payload_bytes'])+int(r['temporary_payload_bytes']) for r in ready])
            row['cumulative_allocator_ms']=sum(int(r['allocator_ns']) for r in allocation if r['policy']==p and r['layout']==layout and r.get('allocator_ns'))/1e6
            row['position_rebuild_ms']=sum(int(r['position_ns']) for r in numeric if r['policy']==p and r['layout']==layout)/1e6
            summary.append(row)
    with (OUT/'diagnostic_summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=summary[0]);w.writeheader();w.writerows(summary)
    fig,axes=plt.subplots(1,2,figsize=(12,4),sharey=True)
    for ax,p in zip(axes,('topk','mtp')):
        for layout in layouts:
            selected=[r for r in accounts if r['policy']==p and r['layout']==layout]
            vals=[sum(int(r['occupied_bytes']) for r in selected if int(r['prediction'])==t)/2**20 for t in range(1,18)]
            ax.plot(range(1,18),vals,label=layout)
        ax.set(title=p+' page occupancy',xlabel='Prediction frame');ax.grid(alpha=.2)
    axes[0].set_ylabel('MiB inside fixed 16 MiB pools');axes[1].legend(fontsize=8);fig.tight_layout();fig.savefig(OUT/'lifecycle_storage.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,4));x=np.arange(5)
    for shift,p in [(-.2,'topk'),(.2,'mtp')]:ax.bar(x+shift,[next(r for r in summary if r['policy']==p and r['layout']==l)['segment_feature_copy_calls'] for l in layouts],width=.4,label=p)
    ax.set_xticks(x,layouts);ax.set_ylabel('Actual np.copyto feature calls over entire trace');ax.legend();fig.tight_layout();fig.savefig(OUT/'segment_copy_calls.png',dpi=160);plt.close(fig)
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
