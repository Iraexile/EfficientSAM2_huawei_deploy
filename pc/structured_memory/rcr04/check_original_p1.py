"""Independently compare native full Self R0 with the fixed original P1 replay."""
from pathlib import Path
import argparse,json,sys,hashlib
import numpy as np
import torch
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--workspace",type=Path,required=True)
    p.add_argument("--device",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"cfa00"))
    import replay as original
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    def f(name,channels):
        return np.fromfile(a.device/name,dtype=np.float32).reshape(-1,1,channels)
    memory=np.zeros((28700,1,64),dtype=np.float32)
    positions=np.zeros_like(memory)
    memory[:4096]=f("diag_F07_cond_raw.bin",64)
    positions[:4096]=f("diag_F07_cond_pos.bin",64)
    x=dict(curr=torch.from_numpy(f("diag_F07_curr.bin",256)),
           curr_pos=torch.from_numpy(f("diag_F07_curr_pos.bin",256)))
    for layer in range(4):
        ids=np.fromfile(a.device/f"diag_F07_tail_pos_ids{layer}.bin",dtype=np.int64)
        raw=f(f"diag_F07_tail_raw{layer}.bin",64)
        pos=f(f"diag_F07_tail_pos{layer}.bin",64)
        assert ids.shape==(5116,) and raw.shape==(5144,1,64)
        memory[ids]=raw[:-28]
        positions[ids]=pos[:-28]
        memory[28672:]=raw[-28:]
        positions[28672:]=pos[-28:]
        mask=np.zeros(20480,dtype=bool)
        mask[ids[ids<24576]-4096]=True
        assert mask.sum()==1020
        x[f"history_mask{layer}"]=torch.from_numpy(mask)
    x["memory"]=torch.from_numpy(memory)
    x["memory_pos"]=torch.from_numpy(positions)
    model=original.Replay(a.workspace)
    with torch.inference_mode():
        output,layers=model.run(x,modes=("dense","dense"),inspect=True)
    expected=torch.from_numpy(np.fromfile(a.device/"diag_F07_ma_output.bin",dtype=np.float32)).reshape_as(output)
    comparison=original.differences(output,expected)
    checks=[]
    for layer,row in enumerate(layers):
        block=np.fromfile(a.device/f"diag_F07_block_ids{layer}.bin",dtype=np.int64)
        smr=np.fromfile(a.device/f"diag_F07_smr_token_ids{layer}.bin",dtype=np.int64)
        checks.append(dict(layer=layer,s64_equal=bool(np.array_equal(block,row["block"])),
                           smr_equal=bool(np.array_equal(smr,np.sort(row["smr"].numpy())))))
    passed=comparison["pass"] and all(v["s64_equal"] and v["smr_equal"] for v in checks)
    a.out.write_text(json.dumps(dict(passed=passed,comparison=comparison,ids=checks,
                                    scope="actual native F7 inputs vs original CFA-00/P1 replay; no candidate snapshot injection"),indent=2)+"\n")
    print("ORIGINAL P1",passed,comparison,checks)
    if not passed:raise SystemExit(3)
if __name__=="__main__":main()
