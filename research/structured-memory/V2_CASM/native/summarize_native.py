import csv,json,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent;OUT=HERE/'results';ROOT=HERE.parents[2]
def main():
    cases=list(csv.DictReader((OUT/'native_python_comparison.csv').open()));assert len(cases)==32 and all(r['status']=='PASS' for r in cases)
    summary=[]
    for case in cases:
        rr=list(csv.DictReader((OUT/(case['case']+'.csv')).open()));assert len(rr)==17
        last=rr[-1];r={k:case[k] for k in ('case','policy','layout','storage_bytes','unified')}
        for k in ('payload','occupied','metadata','internal','external','peak_live_payload','peak_occupied'):
            r['final_'+k]=int(last[k]);r['max_'+k]=max(int(x[k]) for x in rr)
        r['capacity_bytes']=int(last['capacity']);assert r['capacity_bytes']==24*1024*1024;summary.append(r)
    with (OUT/'capacity_comparison.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=summary[0]);w.writeheader();w.writerows(summary)
    result=dict(status='PASS',cases=len(cases),bitwise_read_checks=sum(int(c['read_checks']) for c in cases),union_strict_index_checks=sum(int(c['index_checks']) for c in cases),total_buffer_capacity_per_case=24*1024*1024,sanitizers='MinGW ASan/UBSan link libraries missing; not executed')
    (OUT/'verification.json').write_text(json.dumps(result,indent=2));print(result)
if __name__=='__main__':main()
