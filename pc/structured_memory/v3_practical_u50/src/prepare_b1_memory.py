"""Prepare immutable real-bank Memory Management vectors from the legacy golden chain."""
from pathlib import Path
import json
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;WORKSPACE=ROOT.parents[2]
OUT=ROOT/"artifacts/b1_memory"
def bf16(x):
    u=np.asarray(x,dtype=np.float32).view(np.uint32).copy();u+=np.uint32(0x7fff)+((u>>np.uint32(16))&np.uint32(1));u&=np.uint32(0xffff0000);return u.view(np.float32)
def main():
    OUT.mkdir(parents=True,exist_ok=True);features=[];pointers=[]
    no_ptr=np.load(WORKSPACE/"pc/outputs/ms/no_obj_ptr.npy").astype(np.float32)
    for frame in range(18):
        me=np.load(WORKSPACE/f"pc/golden/memenc_{2 if frame==0 else 4*frame+2:03d}.npz")
        sh=np.load(WORKSPACE/f"pc/golden/samheads_{1 if frame==0 else 4*frame+1:03d}.npz")
        feat=me["out_maskmem_features"][0] # [64,64,64] C,H,W
        tok=feat.reshape(64,4096).T.copy();features.append(bf16(tok))
        ptr=sh["out_obj_ptr"][0].astype(np.float32)
        if float(sh["out_object_score_logits"].reshape(-1)[0])<=0:ptr=no_ptr.copy()
        pointers.append(ptr)
    np.stack(features).astype(np.float32).tofile(OUT/"bank_features.bin");np.stack(pointers).astype(np.float32).tofile(OUT/"bank_pointers.bin")
    for name in ["maskmem_pos_enc.npy","const_maskmem_tpos_enc.npy","const_obj_ptr_tpos_proj_w.npy","const_obj_ptr_tpos_proj_b.npy"]:
        np.load(WORKSPACE/"pc/outputs/ms"/name).astype(np.float32).tofile(OUT/name.replace(".npy",".bin"))
    frames=[]
    for frame in [1,4,7,17]:
        ma=np.load(WORKSPACE/f"pc/golden/memattn_{4*frame:03d}.npz")
        for key in ["in_memory","in_memory_pos"]:ma[key].astype(np.float32).tofile(OUT/f"f{frame:02d}_{key}.bin")
        frames.append({"frame":frame,"shape":list(ma["in_memory"].shape),"num_obj_ptr_tokens":int(ma["meta_num_obj_ptr_tokens"])})
    (OUT/"manifest.json").write_text(json.dumps({"status":"PASS","source":"legacy 18-frame golden bank and memattn inputs","frames":frames,"feature_shape":[18,4096,64],"pointer_shape":[18,256],"bf16_rounding":"round-to-nearest-even before bank append","atol":1e-4,"rtol":1e-4},indent=2)+"\n",encoding="utf-8")
    print("B1_MEMORY_VECTORS_PASS",frames)
if __name__=="__main__":main()
