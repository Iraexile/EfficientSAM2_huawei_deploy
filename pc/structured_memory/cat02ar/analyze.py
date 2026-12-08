import csv,json,statistics as st
from pathlib import Path
HERE=Path(__file__).resolve().parent
def summarize(name):
    p=HERE/'evidence'/name
    rows=list(csv.DictReader((p/'timings.csv').open()))
    label='label' if 'label' in rows[0] else 'case_id'
    result={}
    for case in dict.fromkeys(x[label] for x in rows):
        a=[x for x in rows if x[label]==case];out={}
        for mode in dict.fromkeys(x['mode'] for x in a):
            sub=[x for x in a if x['mode']==mode]
            out[mode]={key:st.median(float(x[key]) for x in sub) for key in ['total_ms','plan_ms','gpu_ms','attention_ms','merge_projection_ms','parts']}
            for baseline in ['flat','dense','uniform']:
                if not any(x['mode']==baseline for x in a):continue
                dif=[float(next(x for x in a if x['mode']==baseline and x['repeat']==r['repeat'])['total_ms'])-float(r['total_ms']) for r in sub]
                out[mode][baseline+'_minus_mode_paired']=dict(median=st.median(dif),min=min(dif),max=max(dif),positive=sum(x>0 for x in dif),n=len(dif))
        result[case]=out
    (p/'summary.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    return result
for name in ['phase1','phase2_probe','phase2','phase3','phase3_prefix','topology_controls']:
    if not (HERE/'evidence'/name/'timings.csv').exists():continue
    s=summarize(name)
    if name in ['phase3_prefix','topology_controls']:
        print(name)
        for case,a in s.items():
            print(case,{m:round(x['total_ms'],3) for m,x in a.items()})
            print('frontier vs flat',a['frontier']['flat_minus_mode_paired'])
