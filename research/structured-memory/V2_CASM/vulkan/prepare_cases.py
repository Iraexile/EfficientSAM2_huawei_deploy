import csv,json,hashlib,struct,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;PARENT=HERE.parent;OUT=HERE/'cases';OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(PARENT))
from core import make_selection,Handle
def main():
    positions=np.load(PARENT/'sm3b_results/canonical_positions.npz');spatial=positions['spatial'].reshape(4096,64).astype(np.float32);temporal=positions['temporal'].reshape(7,64).astype(np.float32);rows=[];assets={}
    def load(p):
        assets[str(p.relative_to(PARENT))]=hashlib.file_digest(p.open('rb'),'sha256').hexdigest();return np.load(p)
    for policy in ('topk','mtp'):
        root=PARENT/f'sm3c_results/{policy}_baseline_strict'
        for t in (1,2,7,12,17):
            data=load(root/f'memory_f{t:03d}.npz')
            frames=[0]+list(range(max(1,t-6),t))
            chosen=[0] if t==1 else ([1] if t==2 else list(range(t-6,t-1)))
            for frame in chosen:
                j=frames.index(frame);feature=data['memory'][j*4096:(j+1)*4096,0].astype(np.float32);age=6 if frame==0 else t-frame-1
                assert np.array_equal(spatial+temporal[age],data['position'][j*4096:(j+1)*4096,0])
                m=np.ones((4,4096),bool) if t<7 else load(root/f'mask_g{frame+1:03d}.npz')['masks']
                variants=[('real',m)]
                if t==7 and frame==1:variants += [('empty',np.zeros_like(m)),('full',np.ones_like(m))]
                for tag,mask in variants:
                    for mode,layout in [(0,'A_dense'),(1,'B_union')]:
                        name=f'{policy}_t{t:02d}_f{frame:02d}_{tag}_{layout}'
                        case=OUT/f'{name}.bin';expected=OUT/f'{name}.expected'
                        with case.open('wb') as f:
                            f.write(struct.pack('<II',mode,age));f.write(feature.tobytes());f.write(spatial.tobytes());f.write(temporal.tobytes());f.write(mask.astype(np.uint8).tobytes())
                        selection=make_selection(Handle(1,'dense',0,1),mask,layout)
                        with expected.open('wb') as f:
                            for l in range(4):
                                ids=np.flatnonzero(mask[l]).astype('<u4');features=feature[ids];pos=(spatial[ids]+temporal[age]).astype('<f4')
                                f.write(struct.pack('<I',len(ids)));f.write(features.tobytes());f.write(ids.tobytes());f.write(pos.tobytes())
                                assert np.array_equal(selection.token_ids[selection.strict[l]],ids)
                        rows.append(dict(case=name,policy=policy,prediction=t,memory_frame=frame,layout=layout,variant=tag,union_tokens=int(np.any(mask,axis=0).sum()),input_sha256=hashlib.file_digest(case.open('rb'),'sha256').hexdigest(),expected_sha256=hashlib.file_digest(expected.open('rb'),'sha256').hexdigest()))
    with (HERE/'case_manifest.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    (HERE/'case_assets_sha256.json').write_text(json.dumps(assets,indent=2));print('Prepared',len(rows),'cases; GPU not executed')
if __name__=='__main__':main()
