"""Independent same-state Q75 Self checks against production SAM2/RCR-02 operations."""
from pathlib import Path
import argparse,copy,json,sys
import numpy as np
import torch
from torch.nn import functional as F
HERE=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--workspace",type=Path,required=True)
    p.add_argument("--kvr",type=Path,required=True)
    p.add_argument("--device",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(4)
    for path in (a.workspace/"pc/structured_memory",a.workspace/"pc/structured_memory/v3_practical_u50/src",
                 a.workspace/"pc/vendor/Efficient-SAM2",a.kvr/"src",HERE.parent/"rcr01",HERE):
        sys.path.insert(0,str(path))
    import p0_smr_trace as p0
    from kvr_graph import KvrOnlineGraph,kvr_input_names
    from experiment import q_map
    from q75_self import Q75Self
    predictor=p0.build_predictor("topk").eval()
    ma=copy.deepcopy(predictor.memory_attention).cpu().eval()
    del predictor
    graph=KvrOnlineGraph(ma,"R0",28,diagnostic=True).eval()
    keep,inverse=q_map(None,"q75")
    wrappers=[Q75Self(base,graph.self_query_cos,graph.self_query_sin,keep,inverse) for base in graph.ma.layers]
    records=[]
    def checked_self(base,state,pos):
        layer=list(graph.ma.layers).index(base)
        actual=wrappers[layer](state,pos)
        norm=base.norm1(state)
        qk=norm+pos if base.pos_enc_at_attn else norm
        module=base.self_attn
        old_sdpa=F.scaled_dot_product_attention
        old_projection=module.out_proj.forward
        shapes=[]
        def rectangular(q,k,v,**kwargs):
            q=q.index_select(2,keep)
            shapes.append([list(q.shape),list(k.shape),list(v.shape)])
            return old_sdpa(q,k,v,**kwargs)
        F.scaled_dot_product_attention=rectangular
        module.out_proj.forward=lambda x:old_projection(x).index_select(1,inverse)
        try:
            update,_=module(qk,qk,v=norm)
        finally:
            F.scaled_dot_product_attention=old_sdpa
            module.out_proj.forward=old_projection
        expected=state+base.dropout1(update)
        delta=(actual-expected).abs()
        passed=torch.allclose(actual,expected,atol=1e-4,rtol=1e-4)
        records.append(dict(layer=layer,passed=passed,max_abs=float(delta.max()),shapes=shapes))
        assert passed,records[-1]
        return actual
    graph.self_attention=checked_self
    def tensor(name,channels):
        x=np.fromfile(a.device/name,dtype=np.float32)
        assert len(x)%channels==0
        return torch.from_numpy(x.reshape(-1,1,channels))
    inputs={"curr":tensor("diag_F07_curr.bin",256),"curr_pos":tensor("diag_F07_curr_pos.bin",256)}
    for layer in range(4):
        for role in ("cond_raw","cond_pos"):
            inputs[f"{role}{layer}"]=tensor(f"diag_F07_{role}.bin",64)
        for role in ("tail_raw","tail_pos"):
            inputs[f"{role}{layer}"]=tensor(f"diag_F07_{role}{layer}.bin",64)
        ids=np.fromfile(a.device/f"diag_F07_tail_pos_ids{layer}.bin",dtype=np.int64)
        inputs[f"tail_pos_ids{layer}"]=torch.from_numpy(ids)
    with torch.inference_mode():
        outputs=graph(*[inputs[name] for name in kvr_input_names("R0")])
    native=np.fromfile(a.device/"diag_F07_ma_output.bin",dtype=np.float32)
    pc=outputs[0].numpy().reshape(-1)
    final=dict(max_abs=float(np.max(np.abs(native-pc))),allclose=bool(np.allclose(native,pc,atol=1e-4,rtol=1e-4)))
    a.out.write_text(json.dumps(dict(self_checks=records,native_vs_pc_final=final),indent=2)+"\n")
    print("SELF SEMANTICS PASS",final)
if __name__=="__main__":main()
