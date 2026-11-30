from pathlib import Path
import sys,csv,json
H=Path(__file__).resolve().parent;sys.path.insert(0,str(H/'plot_deps'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
T=H/'results';O=H/'figures';O.mkdir(exist_ok=True)
def read(p):return list(csv.DictReader(p.open(encoding='utf-8')))
d=read(T/'dispatch_table.csv');raw=read(T/'dispatch_samples.csv');p=read(T/'profiling_perturbation.csv')
colors=['#355c9b','#dc8345','#e6b56c','#8dbd9d','#338578','#a65379'];names=['QK','Reduce max','Exp-sub-max','Reduce sum','Divide sum','PV']
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'savefig.bbox':'tight'})
def save(fig,name):
 fig.savefig(O/(name+'.png'),dpi=180);fig.savefig(O/(name+'.svg'));plt.close(fig)
for scope,rs in [('dynamic_cross',[r for r in d if 'dynamic_' in r['case']]),('fixed_k01',[r for r in d if 'memattn_k01' in r['case']])]:
 keys=sorted({(r['case'],r['layer']) for r in rs});fig,ax=plt.subplots(figsize=(11,max(4,len(keys)*.3)))
 left=np.zeros(len(keys));labels=[a.replace('p4_dynamic_','') if scope=='dynamic_cross' else b for a,b in keys]
 for i in range(6):
  x=np.array([float(next(r for r in rs if (r['case'],r['layer'])==k and int(r['dispatch'])==i)['P50']) for k in keys]);ax.barh(range(len(keys)),x,left=left,color=colors[i],label=names[i]);left+=x
 ax.set(yticks=range(len(keys)),yticklabels=labels,xlabel='GPU dispatch intervals, ms (sum of component medians)',title=f'{scope}: original SDPA, FP32 pack1; N=10/dispatch; strict correctness PASS');ax.legend(loc='upper left',bbox_to_anchor=(1.01,1));ax.invert_yaxis();fig.tight_layout();save(fig,'dispatch_stack_'+scope)
 keys=sorted({(r['case'],r['layer']) for r in rs});fig,ax=plt.subplots(figsize=(10,max(4,len(keys)*.25)));left=np.zeros(len(keys))
 for label,ids,col in [('QK',[0],colors[0]),('Softmax',[1,2,3,4],colors[2]),('PV',[5],colors[5])]:
  x=np.array([sum(float(r['time_share_percent']) for r in rs if (r['case'],r['layer'])==k and int(r['dispatch']) in ids) for k in keys]);ax.barh(range(len(keys)),x,left=left,color=col,label=label);left+=x
 ax.set(yticks=range(len(keys)),yticklabels=labels,xlabel='Mean share of measured SDPA outer GPU interval, %',title=f'{scope}; FP32, N=10; strict PASS; no DRAM counters');ax.legend();ax.invert_yaxis();fig.tight_layout();save(fig,'time_shares_'+scope)
fig,ax=plt.subplots(figsize=(9,5))
for i,label,col in [(0,'QK',colors[0]),(5,'PV',colors[5])]:
 rr=[r for r in d if int(r['dispatch'])==i and 'dynamic_' in r['case']];nk=[int(r['shape'].split('N=')[1].split(';')[0]) if i==0 else int(r['shape'].split('K=')[1].split(';')[0]) for r in rr]
 ax.scatter(nk,[float(r['effective_GFLOPs_s']) for r in rr],label=label,color=col)
ax.set(xlabel='Actual key length Nk',ylabel='Algorithmic effective GFLOPs/s (2MNK)',title='Dynamic Cross Replay; FP32; N=10; strict PASS\nNot device peak or hardware utilization');ax.legend();fig.tight_layout();save(fig,'qk_pv_shape_throughput')
first=next(r for r in raw if r['phase']=='measured' and 'topk_f007_l0' in r['case']);g=[r for r in raw if r['case']==first['case'] and r['layer']==first['layer'] and r['iteration']==first['iteration']];start=int(g[0]['timestamp_begin']);period=156.25/1e6
fig,ax=plt.subplots(figsize=(11,3))
for r in g:
 i=int(r['index']);a=(int(r['timestamp_after_barrier'])-start)*period;b=(int(r['timestamp_end'])-start)*period;ax.barh(0,b-a,left=a,color=colors[i],label=names[i])
ax.set(xlabel='Relative GPU timestamp, ms',yticks=[0],yticklabels=['one original SDPA submission'],title='Top-K F7 L0: one FP32 measured sample; no per-dispatch submits\nHost submit/wait overlaps GPU; inter-query gaps are not pure barrier time');ax.legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,-.25));fig.tight_layout();save(fig,'gpu_dispatch_timeline')
fig,ax=plt.subplots(figsize=(10,4));ax.axhline(0,color='gray',lw=1);ax.bar(range(len(p)),[float(r['delta_percent']) for r in p],color='#4779aa');ax.set(xlabel='SDPA instance (24 dynamic + 8 fixed)',ylabel='Instrumented/control median change, %',title='Profiling disturbance; GPU outer interval, N=10/mode, BAAB\nIncludes sequential-device fluctuation; not a causal kernel speedup');fig.tight_layout();save(fig,'profiling_disturbance')
manifest=dict(source_csv=['dispatch_table.csv','dispatch_samples.csv','profiling_perturbation.csv'],precision='FP32_pack1',correctness='strict_PASS',N=10,scope='P4-A/B_only',pending_figures=['hardware_calibration','bandwidth_vs_working_set','roofline','kernel_ablation','structured_memory_retest','full_model'])
(O/'figure_sources.json').write_text(json.dumps(manifest,indent=2));print('Generated figures from raw-derived CSV only')
from matplotlib.patches import FancyBboxPatch
components=read(T/'case_components.csv');first=next(r for r in components if 'topk_f007_l0' in r['case']);fig,ax=plt.subplots(figsize=(12,3));ax.axis('off')
boxes=[('PC-derived Q/K/V\nProjection + RoPE\nnot GPU-measured here','#dddddd'),(f"QK + Score write\n{float(first['QK_ms']):.2f} ms",colors[0]),(f"4 Softmax dispatches\nmedian sum {float(first['Softmax_four_median_sum_ms']):.2f} ms",colors[2]),(f"PV\n{float(first['PV_ms']):.2f} ms",colors[5]),('Permute / Reshape\nOutput projection\nGPU outer timings saved','#b7cadf')]
for i,(text,color) in enumerate(boxes):
 x=.01+i*.2;ax.add_patch(FancyBboxPatch((x,.25),.17,.5,boxstyle='round,pad=.008',facecolor=color,edgecolor='#555',transform=ax.transAxes));ax.text(x+.085,.5,text,ha='center',va='center',transform=ax.transAxes,fontsize=9,color='white' if i in (1,3) else 'black')
 if i<4:ax.annotate('',xy=(x+.195,.5),xytext=(x+.177,.5),xycoords='axes fraction',arrowprops=dict(arrowstyle='->'))
ax.set_title('Actual finite Cross Replay flow: Top-K F7 L0; FP32, strict PASS, N=10\nNot complete model: Self-Attention / FFN / selector / memory lifecycle excluded');save(fig,'actual_replay_flow')
fullrun=Path(json.loads((T/'summary.json').read_text())['run']);smoke=json.loads((H/'jobs_smoke.json').read_text());fixedjob=H/'device_results'/smoke['run']/'p4_memattn_k01'
fig,axs=plt.subplots(1,2,figsize=(10,4))
for ax,job,title in [(axs[0],fixedjob,'K01 fixed Memory Attention graph'),(axs[1],fullrun/'p4_dynamic_topk_f007_l0','Top-K F7 L0 finite Cross Replay')]:
 modes={r['iteration']:r['instrumented'] for r in read(job/'fine_modes.csv')};allrows=[r for r in read(job/'fine_samples.csv') if r['phase']=='measured' and modes[r['iteration']]=='0'];iterations=sorted({r['iteration'] for r in allrows});values=[]
 for category in ('SDPA','Gemm','Other'):
  values.append(np.median([sum(float(r['gpu_ms']) for r in allrows if r['iteration']==it and (r['layer_type']==category if category!='Other' else r['layer_type'] not in ('SDPA','Gemm'))) for it in iterations]))
 ax.bar(['SDPA','Gemm','Other'],values,color=[colors[0],colors[5],'#999999']);ax.set(title=title,ylabel='Sum of layer GPU intervals, ms');ax.tick_params(axis='x',rotation=20)
fig.suptitle('Different scopes, separate axes: FP32 strict PASS, control N=10\nNot continuous graph GPU time or end-to-end latency');fig.tight_layout();save(fig,'fixed_and_dynamic_scope_breakdown')
run=Path(json.loads((T/'summary.json').read_text())['run']);job=run/'p4_dynamic_topk_f007_l0';modes={r['iteration']:r['instrumented'] for r in read(job/'fine_modes.csv')};rs=[r for r in read(job/'fine_samples.csv') if r['layer_type']=='SDPA' and r['phase']=='measured' and modes[r['iteration']]=='1'];fig,ax=plt.subplots(figsize=(9,3))
keys=['gpu_ms','host_submit_wait_ms','host_encode_ms'];vals=[np.median([float(r[k]) for r in rs]) for k in keys];ax.barh(['GPU outer interval','Host submit + wait (overlaps GPU)','Host record / preparation'],vals,color=['#355c9b','#a65379','#dc8345']);ax.set(xlabel='Separate duration medians, ms',title='Top-K F7 L0, instrumented FP32, N=10; strict PASS\nNot aligned clock domains; durations must not be stacked or added');fig.tight_layout();save(fig,'host_gpu_duration_relationship')
