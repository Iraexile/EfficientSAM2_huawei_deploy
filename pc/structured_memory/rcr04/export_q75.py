"""Export one existing native R0 graph with Q100 or Q75 Self wrapping."""
from pathlib import Path
import argparse,copy,json,sys
import numpy as np
import torch
import onnx

HERE=Path(__file__).resolve().parent
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--workspace",type=Path,required=True)
    parser.add_argument("--kvr",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--frame",type=int,default=7)
    parser.add_argument("--mode",choices=("q100","q75"),required=True)
    parser.add_argument("--diagnostic",action="store_true")
    a=parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    for p in (a.workspace/"pc/structured_memory",a.workspace/"pc/structured_memory/v3_practical_u50/src",
              a.workspace/"pc/vendor/Efficient-SAM2",a.kvr/"src",HERE.parent/"rcr01",HERE):
        sys.path.insert(0,str(p))
    import export_graphs as existing
    import p0_smr_trace as p0
    from kvr_graph import KvrOnlineGraph,kvr_input_names,kvr_output_names
    from experiment import q_map
    from q75_self import Q75Self
    predictor=p0.build_predictor("topk").eval()
    ma=copy.deepcopy(predictor.memory_attention).cpu().eval()
    del predictor
    raw=existing.frame_inputs(a.frame)
    inputs=existing.build_inputs("R0",raw,[],[],[])
    graph=KvrOnlineGraph(copy.deepcopy(ma),"R0",raw["num_ptr"],diagnostic=a.diagnostic).eval()
    original=copy.deepcopy(graph)
    keep,inverse=q_map(None,"q75") if a.mode=="q75" else (torch.arange(4096),torch.arange(4096))
    wrappers=torch.nn.ModuleList([Q75Self(b,graph.self_query_cos,graph.self_query_sin,keep,inverse)
                                 for b in graph.ma.layers])
    graph.add_module("q75_wrappers",wrappers)
    # This method changes only the existing Self branch.
    graph.self_attention=lambda base,state,pos:wrappers[list(graph.ma.layers).index(base)](state,pos)
    names=kvr_input_names("R0")
    values=[torch.from_numpy(inputs[n]) for n in names]
    a.out.mkdir(parents=True,exist_ok=True)
    with torch.inference_mode():
        actual=graph(*values)
        full=original(*values)
    checks=[]
    for name,x,y in zip(kvr_output_names("R0",a.diagnostic),actual,full):
        integer=not x.is_floating_point()
        eq=torch.equal(x,y) if integer else torch.allclose(x,y,atol=1e-4,rtol=1e-4)
        checks.append(dict(name=name,match=bool(eq),max_abs=float((x-y).abs().max())))
    if a.mode=="q100": assert all(v["match"] for v in checks),checks
    assert all(torch.isfinite(v).all() for v in actual)
    path=a.out/"model.onnx"
    torch.onnx.export(graph,tuple(values),str(path),input_names=names,output_names=kvr_output_names("R0",a.diagnostic),
                      opset_version=17,dynamo=False)
    ort=existing.ort_check("R0",inputs,path,dict(zip(kvr_output_names("R0",a.diagnostic),actual)),a.diagnostic)
    inferred=onnx.shape_inference.infer_shapes(onnx.load(path))
    shape={v.name:[x.dim_value for x in v.type.tensor_type.shape.dim] for v in inferred.graph.value_info}
    matmuls=[dict(name=n.name,inputs=[shape.get(x) for x in n.input],output=shape.get(n.output[0]))
             for n in inferred.graph.node if n.op_type=="MatMul"]
    (a.out/"export.json").write_text(json.dumps(dict(mode=a.mode,frame=a.frame,checks=checks,ort=ort,matmuls=matmuls),indent=2))
    print("EXPORT PASS",a.mode,a.frame,flush=True)
if __name__=="__main__":main()
