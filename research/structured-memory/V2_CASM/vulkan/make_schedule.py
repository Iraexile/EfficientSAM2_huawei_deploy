"""Only prepare a counterbalanced future measurement schedule; never run a device."""
import csv,itertools,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
p=json.loads((HERE/'benchmark_protocol.json').read_text());rows=[]
orders=list(itertools.permutations(['B0_original','B1_rolling','B2_union']))
for scope in ('single_operator','complete_memory_lifecycle'):
    for r,order in enumerate(orders):
        for repeat in range(10):
            for slot,baseline in enumerate(order):rows.append(dict(scope=scope,round=r,repeat=repeat,slot=slot,baseline=baseline,storage='FP32',feature_pool_bytes=p['performance']['fixed_feature_pool_bytes'],status='NOT_RUN'))
assert all(sum(x['baseline']==b and x['scope']==s for x in rows)==60 for b in orders[0] for s in ('single_operator','complete_memory_lifecycle'))
with (HERE/'measurement_schedule.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
print('Prepared',len(rows),'schedule entries; no performance measurements')
