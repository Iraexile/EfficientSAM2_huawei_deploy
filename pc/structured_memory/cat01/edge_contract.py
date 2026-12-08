"""Synthetic edge checks for CAT-01 stable segment combine and uneven tiles."""
import json
import threading
import torch
import bench

torch.manual_seed(20261208)
results=[]
for scale in (1.0,100.0):
    q=torch.randn(7,256)*scale
    k=torch.randn(13,256)*scale
    v=torch.randn(13,256)
    ref=torch.softmax((q@k.T)*bench.SCALE,dim=1)@v
    indices=[torch.tensor(x,dtype=torch.long) for x in ((0,1,2,3),(4,5,6),(7,8,9),(10,11,12),())]
    parts=[bench.task(q,k.index_select(0,idx),v.index_select(0,idx),threading.Barrier(1))
           for idx in indices]
    m=torch.stack([x[0] for x in parts]).max(dim=0).values
    factors=[torch.exp(x[0]-m) for x in parts]
    l=sum((f*x[1] for f,x in zip(factors,parts)))
    z=sum((f*x[2] for f,x in zip(factors,parts)))
    split=z/l
    row_parts=[bench.task_q(qq,k,v,threading.Barrier(1))
               for qq in torch.tensor_split(q,4,dim=0)]
    query=torch.cat([x[2]/x[1] for x in row_parts],dim=0)
    record=dict(input_scale=scale,nq=7,nk=13,kv_segment_lengths=[len(i) for i in indices],
                q_tile_lengths=[int(x.shape[0]) for x in torch.tensor_split(q,4,dim=0)],
                split_kv_max_abs=(split-ref).abs().max().item(),
                split_q_max_abs=(query-ref).abs().max().item(),
                all_finite=bool(torch.isfinite(split).all() and torch.isfinite(query).all()))
    record["pass_gate"]=record["all_finite"] and record["split_kv_max_abs"]<=1e-4 and record["split_q_max_abs"]<=1e-4
    results.append(record)
path=bench.EVIDENCE/"edge_contract.json"
path.write_text(json.dumps({"cases":results,"all_pass":all(r["pass_gate"] for r in results),
                            "note":"Synthetic task-level check; fixed real-case Q=4096 and condition=2048 have no query tile tail."},indent=2)+"\n")
print(path.read_text())
if not all(r["pass_gate"] for r in results):raise SystemExit(1)
