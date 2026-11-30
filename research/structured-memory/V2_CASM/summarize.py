"""Generate SM3-A figures and evidence summary without changing old artifacts."""
import csv,hashlib,json,time,sys
from pathlib import Path
import numpy as np
sys.path.append('C:/Users/hp/AppData/Roaming/kimi-desktop/daimon-share/daimon/runtime/python/.venv/Lib/site-packages')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from casm import layouts
OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[1]
def read(name):return list(csv.DictReader((OUT/name).open()))
def main():
    u=read('union_statistics.csv');s=read('signature_statistics.csv');l=read('layout_comparison.csv');g=read('graycode_oracle.csv');life=read('lifecycle_trace.csv');num=read('attention_numeric_oracle.csv')
    # Consolidated numeric table preserves structure and attention test boundaries.
    strict=[r for r in read('numeric_oracle.csv') if r['test']=='STRICT_FEATURE_POSITION_IDS']
    columns=list(dict.fromkeys(k for r in strict+num for k in r))
    for r in num:r['status']='PASS' if int(r['violations'])==0 and int(r['nonfinite'])==0 else 'FAIL'
    with (OUT/'numeric_oracle.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=columns);w.writeheader();w.writerows(strict+num)
    fig,ax=plt.subplots(1,2,figsize=(11,4))
    for a,policy in zip(ax,('topk','mtp')):
        selected=[r for r in u if r['policy']==policy];mat=np.zeros((4,4))
        for i in range(4):
            for j in range(4):
                mat[i,j]=1 if i==j else np.mean([float(r[f'jaccard_{min(i,j)}{max(i,j)}']) for r in selected])
        im=a.imshow(mat,vmin=0,vmax=1);a.set_title(policy+' mean Jaccard');a.set_xticks(range(4));a.set_yticks(range(4))
        for i in range(4):
            for j in range(4):a.text(j,i,f'{mat[i,j]:.2f}',ha='center',va='center',color='white' if mat[i,j]<.5 else 'black')
    fig.colorbar(im,ax=ax.ravel().tolist());fig.savefig(OUT/'overlap.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,4))
    for policy in ('topk','mtp'):
        ax.plot(range(1,16),[np.mean([int(r['tokens']) for r in s if r['policy']==policy and int(r['signature'])==i]) for i in range(1,16)],marker='o',label=policy)
    ax.set(xlabel='Access signature (bit l = layer l)',ylabel='Mean tokens per historical frame');ax.legend();fig.tight_layout();fig.savefig(OUT/'signature_distribution.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,4));names=list(dict.fromkeys(r['layout'] for r in l));x=np.arange(len(names))
    for offset,policy in [(-.2,'topk'),(.2,'mtp')]:
        # Sum 4 layers for each frame, then mean over 16 frames.
        means=[sum(int(r['ranges']) for r in l if r['policy']==policy and r['layout']==name)/16 for name in names]
        ax.bar(x+offset,means,width=.4,label=policy)
    ax.set_xticks(x,names,rotation=25);ax.set_ylabel('Total ranges across four layers / frame');ax.legend();fig.tight_layout();fig.savefig(OUT/'layout_ranges.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4));storage=read('storage_curve.csv')
    for policy in ('topk','mtp'):
        rr=[r for r in storage if r['policy']==policy];ax.plot([int(r['frame']) for r in rr],[int(r['casm_feature_payload_bytes'])/2**20 for r in rr],label=policy+' CASM payload')
    ax.plot([int(r['frame']) for r in rr],[int(r['dense_feature_bytes'])/2**20 for r in rr],label='active dense payload',linestyle='--');ax.set(xlabel='Inference frame',ylabel='Feature logical payload MiB (not allocated GPU memory)');ax.legend();fig.tight_layout();fig.savefig(OUT/'lifecycle_storage.png',dpi=160);plt.close(fig)
    stats={}
    for policy in ('topk','mtp'):
        stats[policy]={}
        for key in u[0]:
            if key in ('policy','object','memory_frame','generated_at'):continue
            vals=[float(r[key]) for r in u if r['policy']==policy]
            stats[policy][key]={'mean':float(np.mean(vals)),'median':float(np.median(vals)),'min':min(vals),'max':max(vals),'min_memory_frame':int([r for r in u if r['policy']==policy][int(np.argmin(vals))]['memory_frame']),'max_memory_frame':int([r for r in u if r['policy']==policy][int(np.argmax(vals))]['memory_frame'])}
    stats['attention']=dict(tests=len(num),failures=sum(r['status']=='FAIL' for r in num),mask_changes=sum(int(r['mask_changed']) for r in num),maxabs=max(float(r['maxabs']) for r in num))
    stats['layouts']={p:{name:sum(int(r['ranges']) for r in l if r['policy']==p and r['layout']==name)/16 for name in names} for p in ('topk','mtp')}
    stats['gray_gap_histogram']={str(gap):sum(int(r['gray_gap'])==gap for r in g) for gap in range(2)}
    stats['reuse']={p:{'observed_mean':float(np.mean([int(r['observed_sparse_reuses']) for r in life if r['policy']==p])),'fully_observed_mean':float(np.mean([int(r['observed_sparse_reuses']) for r in life if r['policy']==p and r['right_censored']=='0']))} for p in ('topk','mtp')}
    bench=[]
    for p in ('topk','mtp'):
        d=np.load(ROOT/f'pc/structured_memory/p0/{p}/masks/gen_f008_o0.npz');m=np.stack([d[f'layer{i}'] for i in range(4)])
        for rep in range(5):
            t=time.perf_counter();orders=layouts(m);elapsed=(time.perf_counter()-t)*1000
            bench.append(dict(policy=p,repetition=rep,all_layout_build_cpu_ms=elapsed,scope='Python NumPy all A-F builds; not mobile not DMA'))
    with (OUT/'pc_build_timing.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=bench[0]);w.writeheader();w.writerows(bench)
    # Read historical context in full and preserve source/asset provenance.
    manifest=json.loads((OUT/'assets_sha256.json').read_text())
    contexts=['STRUCTURED_MEMORY_ARCHITECTURE.md','STRUCTURED_MEMORY_EXPERIMENT_PLAN.md','STRUCTURED_MEMORY_DATAFLOW_AUDIT.md','pc/structured_memory/P0_ACCEPTANCE_REPORT.md','pc/structured_memory/P1_ACCEPTANCE_REPORT.md','pc/structured_memory/P2A_ACCEPTANCE_REPORT.md','pc/structured_memory/P2B_PATH_REVIEW_REPORT.md','HISTORICAL_RESULTS_ERRATA.md','GPU_FINE_PROFILING_VALIDATION_REPORT.md','pc/vendor/Efficient-SAM2/sam2/modeling/memory_attention.py','pc/vendor/Efficient-SAM2/sam2/sam2_video_predictor.py','pc/vendor/Efficient-SAM2/sam2/build_sam.py']
    for rel in contexts:
        p=ROOT/rel;p.read_text(encoding='utf-8');manifest[rel]={'sha256':hashlib.file_digest(p.open('rb'),'sha256').hexdigest(),'bytes':p.stat().st_size}
    for policy in ('topk','mtp'):
        for frame in (7,17):
            for layer in range(4):
                rel=f'pc/structured_memory/p1/layer_io/{policy}/layerio_f{frame:03d}_l{layer}.npz'
                p=ROOT/rel;manifest[rel]={'sha256':hashlib.file_digest(p.open('rb'),'sha256').hexdigest(),'bytes':p.stat().st_size}
    (OUT/'assets_sha256.json').write_text(json.dumps(manifest,indent=2));(OUT/'final_summary.json').write_text(json.dumps(stats,indent=2));print(json.dumps({k:v for k,v in stats.items() if k not in ('topk','mtp')},indent=2))
if __name__=='__main__':main()
