"""Regenerate canonical spatial/temporal positions from original model, not ma_io."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];OUT=HERE/'sm3b_results';OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(ROOT/'pc/structured_memory'))
import p0_smr_trace as p0
import torch
from sam2.modeling.sam2_utils import get_1d_sine_pe

def main():
    with torch.inference_mode():
        m=p0.build_predictor('topk')
        spatial=m.memory_encoder.position_encoding(torch.zeros((1,64,64,64),device='cuda')).flatten(2).permute(2,0,1).cpu().numpy().reshape(4096,64)
        values=dict(spatial=spatial,temporal=m.maskmem_tpos_enc.detach().cpu().numpy())
        for t in range(1,18):
            frames=[0]+list(range(t-1,max(0,t-16),-1))
            diff=torch.tensor([t-f for f in frames],device='cuda')
            pos=get_1d_sine_pe(diff/15,dim=256)
            pos=m.obj_ptr_tpos_proj(pos).unsqueeze(1).expand(-1,1,64).repeat_interleave(4,dim=0)
            values[f'pointer_pos_{t}']=pos.cpu().numpy().reshape(-1,64)
        np.savez(OUT/'canonical_positions.npz',**values)
        meta=dict(torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),source='Original MemoryEncoder.position_encoding + trained maskmem_tpos_enc + original pointer sine/project code; no saved combined memory_pos used',checkpoint_sha256=p0.sha256_file(p0.CKPT))
        (OUT/'position_provenance.json').write_text(json.dumps(meta,indent=2))
    print('canonical positions regenerated from model')
if __name__=='__main__':main()
