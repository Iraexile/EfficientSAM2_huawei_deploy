#!/usr/bin/env python3
"""Theoretical MAC/FLOP accounting from verified ncnn param shapes and P0 traces.
1 MAC = 2 FLOPs. No device-time claims are made in this file.
"""
from pathlib import Path
import csv,json,re
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'pc/structured_memory/gpu_fine_profile'
NQ=4096;D=256;KV=64;FFN=2048;HEADS=1;HEAD_DIM=256

def linear(n,ci,co):
    mac=n*ci*co
    return dict(macs=mac,flops=2*mac,read_bytes=4*(n*ci+ci*co+co),write_bytes=4*n*co,
                input_shape=f'[{n},{ci}]',weight_shape=f'[{co},{ci}]',output_shape=f'[{n},{co}]')
def sdpa(nq,nk):
    mac=2*nq*nk*D # QK^T plus AV, all heads (one head x 256)
    return dict(macs=mac,flops=2*mac,read_bytes=4*(nq+2*nk)*D,write_bytes=4*nq*D,
                input_shape=f'q[{HEADS},{nq},{HEAD_DIM}],k/v[{HEADS},{nk},{HEAD_DIM}]',
                weight_shape='none',output_shape=f'[{HEADS},{nq},{HEAD_DIM}]',
                materialized_score_bytes=4*nq*nk)

def layer_rows(case,group,frame,layer,nk,obj):
    rows=[]
    def add(stage,kind,d):
        rows.append(dict(case=case,group=group,frame=frame,layer=layer,stage=stage,kind=kind,
                         nq=NQ,nk=nk,dtype='float32',heads=HEADS,head_dim=HEAD_DIM,
                         num_obj_ptr_tokens=obj,**d))
    # self attention
    for s in ['q_proj','k_proj','v_proj','out_proj']:
        add('self_'+s,'GEMM',linear(NQ,D,D))
    add('self_sdpa','SDPA',sdpa(NQ,NQ))
    # cross attention
    add('cross_q_proj','GEMM',linear(NQ,D,D))
    add('cross_k_proj','GEMM',linear(nk,KV,D))
    add('cross_v_proj','GEMM',linear(nk,KV,D))
    add('cross_out_proj','GEMM',linear(NQ,D,D))
    add('cross_sdpa','SDPA',sdpa(NQ,nk))
    add('ffn_linear1','GEMM',linear(NQ,D,FFN))
    add('ffn_linear2','GEMM',linear(NQ,FFN,D))
    # Non-MAC estimates, documented separately; object pointer tokens excluded from RoPE.
    rope=3*D*(2*NQ + (nk-obj)) # complex multiply = 6 FLOPs per pair = 3*D per token
    softmax=5*NQ*(NQ+nk)
    for stage,fl in [('rope_qk',rope),('softmax_self_and_cross',softmax),
                     ('layernorm_3_blocks',3*5*NQ*D),('relu_ffn',NQ*FFN)]:
        add(stage,'OTHER_ESTIMATE',dict(macs=0,flops=fl,read_bytes=-1,write_bytes=-1,
              input_shape='see source',weight_shape='none',output_shape='see source'))
    return rows

cases=[]
for name,nk,obj in [('G0_k01',4100,4),('G0_k07',28700,28),('G0_steady',28736,64)]:
    for l in range(4): cases += layer_rows(name,'G0_FULL','-',l,nk,obj)
import numpy as np
for cfg in ['topk','mtp']:
    for f in [7,12,17]:
        for l in range(4):
            source=ROOT/f'pc/structured_memory/p1/layer_io/{cfg}/layerio_f{f:03d}_l{l}.npz'
            with np.load(source,allow_pickle=False) as trace:
                obj=int(trace['num_k_exclude_rope'])
                kept=int(trace['mem_mask'].sum())
                n_k=int(trace['k'].shape[1])
            assert n_k==28672+obj
            nk=8192+obj+kept
            cases += layer_rows(f'E0_{cfg}_f{f:03d}_l{l}','E0_DYNAMIC_SMR',f,l,nk,obj)

fields=list(dict.fromkeys(k for r in cases for k in r))
with (OUT/'theory_stage_details.csv').open('w',newline='',encoding='utf-8') as fo:
    w=csv.DictWriter(fo,fieldnames=fields);w.writeheader();w.writerows(cases)

agg={}
for r in cases:
    a=agg.setdefault(r['case'],dict(case=r['case'],group=r['group'],frame=r['frame'],layer=r['layer'],
        nq=NQ,nk=r['nk'],dtype='float32',heads=HEADS,head_dim=HEAD_DIM,
        num_obj_ptr_tokens=r['num_obj_ptr_tokens'],
        sdpa_macs=0,gemm_macs=0,other_flops_estimate=0,sdpa_read_bytes=0,sdpa_write_bytes=0,
        gemm_read_bytes=0,gemm_write_bytes=0,score_materialization_bytes=0))
    if r['kind']=='SDPA':
        a['sdpa_macs']+=r['macs'];a['sdpa_read_bytes']+=r['read_bytes'];a['sdpa_write_bytes']+=r['write_bytes'];a['score_materialization_bytes']+=r['materialized_score_bytes']
    elif r['kind']=='GEMM':
        a['gemm_macs']+=r['macs'];a['gemm_read_bytes']+=r['read_bytes'];a['gemm_write_bytes']+=r['write_bytes']
    else:a['other_flops_estimate']+=r['flops']
aggrows=[]
for a in agg.values():
    a['sdpa_gflops']=2*a['sdpa_macs']/1e9;a['gemm_gflops']=2*a['gemm_macs']/1e9
    a['sdpa_gemm_mac_ratio']=a['sdpa_macs']/a['gemm_macs']
    aggrows.append(a)
with (OUT/'theory_table_b.csv').open('w',newline='',encoding='utf-8') as fo:
    w=csv.DictWriter(fo,fieldnames=list(aggrows[0]));w.writeheader();w.writerows(aggrows)

# Verify G0 Gemm accounting directly from the exported ncnn params.
param_checks=[]
for graph,case in [('memattn_k01','G0_k01'),('memattn_k07','G0_k07'),('memattn_steady','G0_steady')]:
    text=(ROOT/f'experiments/artifacts/gpu-suite/{graph}/model.param').read_text()
    total=0;count=0;shapes={}
    for line in text.splitlines():
        if not line.startswith('Gemm'):continue
        vals=dict(re.findall(r'(\d+)=(-?\d+)',line))
        n,m,k=int(vals['7']),int(vals['8']),int(vals['9'])
        total+=n*m*k;count+=1;shapes[f'{n}x{m}x{k}']=shapes.get(f'{n}x{m}x{k}',0)+1
    formula=sum(r['gemm_macs'] for r in aggrows if r['case']==case)
    param_checks.append(dict(graph=case,gemm_layers=count,param_gemm_macs=total,formula_gemm_macs=formula,
                             difference=total-formula,shapes=shapes))
(OUT/'theory_param_verification.json').write_text(json.dumps(param_checks,indent=2),encoding='utf-8')
print(json.dumps(dict(cases=aggrows,param_checks=param_checks),indent=2))
