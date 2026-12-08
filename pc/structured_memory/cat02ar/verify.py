"""Exact ordered-model oracle and independent evidence aggregation."""
import runtime
import json,csv,math,time,hashlib
from pathlib import Path
import numpy as np
from native import frontier_make
from plans import tokens
HERE=Path(__file__).resolve().parent
import argparse
ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,default=HERE/'evidence/audit.json');args=ap.parse_args()
cases=json.loads((HERE.parent/'cat01/evidence/capture_manifest.json').read_text())['cases']
checks=[]
for c in [cases[0],cases[35],cases[-1]]:
    ids=np.array(tokens(c['block_ids'])+list(range(4096,9276)))
    n=math.ceil(len(ids)/16);edges=np.minimum(np.arange(n+1)*16,len(ids))
    trans=np.r_[0,np.cumsum(ids[1:]//64!=ids[:-1]//64)]
    for alpha,beta,over in [(1.,0.,8.),(1.,64.,8.)]:
        for s in [2,8,16]:
            # Exact DP independent of greedy implementation.
            dp=np.full(n+1,np.inf);dp[0]=0
            for _ in range(s):
                nxt=np.full(n+1,np.inf);nxt[0]=0
                for j in range(1,n+1):
                    i=np.arange(j)
                    cost=over+alpha*(edges[j]-edges[i])+beta*(1+trans[edges[j]-1]-trans[edges[i]])
                    nxt[j]=np.minimum(np.maximum(dp[:j],cost).min(),dp[j])
                dp=nxt
            ix,st,ln=frontier_make(c['block_ids'],s,alpha,beta,over)
            assert np.array_equal(ix,ids) and sum(ln)==7228 and len(ln)<=s
            actual=max(over+alpha*l+beta*len(set(ix[a:a+l]//64)) for a,l in zip(st,ln))
            assert abs(actual-dp[n])<1e-6,(actual,dp[n])
            checks.append(dict(case=c['case_id'],splits=s,alpha=alpha,beta=beta,oracle=float(dp[n]),greedy=float(actual),
                               padding_tokens=int(sum(math.ceil(int(l)/32)*32-int(l) for l in ln))))
# Diagnostics are recursive structures, so collect only records explicitly bearing numeric errors.
diagnostics=[]
def visit(x,path):
    if isinstance(x,dict):
        if all(k in x for k in ['abs','raw_abs','rank_diff','set_diff']):diagnostics.append(dict(path=path,**{k:x[k] for k in ['abs','normalized','raw_abs','rank_diff','set_diff']}))
        for k,v in x.items():visit(v,path+'/'+k)
    elif isinstance(x,list):
        for i,v in enumerate(x):visit(v,path+'/'+str(i))
for p in (HERE/'evidence').rglob('*.json'):
    if 'diagnostics' in p.name:visit(json.loads(p.read_text()),p.relative_to(HERE).as_posix())
assert diagnostics and all(math.isfinite(x[k]) for x in diagnostics for k in ['abs','normalized','raw_abs'])
counts={p.parent.name:sum(1 for _ in csv.DictReader(p.open())) for p in (HERE/'evidence').rglob('timings.csv')}
f=json.loads((HERE/'evidence/calibration/frontiers.json').read_text())
ratio=[(x['wave_model_ms']+x['merge_ms'])/x['median_ms'] for x in f['records']]
result=dict(oracle=checks,numerical_comparisons=len(diagnostics),
            numerical_max={k:max(x[k] for x in diagnostics) for k in ['abs','normalized','raw_abs','rank_diff','set_diff']},
            raw_timing_rows=counts,total_timing_rows=sum(counts.values()),
            model_predicted_to_measured_ratio=[min(ratio),max(ratio)],
            effective_qk_pv_flops=4*4096*7228*256,
            recent_bytes=4096*4096*4,partial_bytes_per_split=4096*(256+1)*4,
            required_original_v2_report_sha256=hashlib.sha256(__import__('subprocess').check_output(['git','show','983d0b77084267391f333430d119769f19ee452a:pc/structured_memory/cat02a/CAT02A_RESEARCH_REPORT.md'])).hexdigest())
args.out.parent.mkdir(parents=True,exist_ok=True)
args.out.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
print(json.dumps({k:v for k,v in result.items() if k!='oracle'}))
