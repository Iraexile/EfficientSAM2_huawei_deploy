"""Real online baseline fixtures; byte-for-byte native/Python streaming oracle."""
import csv,hashlib,json,subprocess,sys,struct
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;PARENT=HERE.parent;ROOT=PARENT.parents[1];OUT=HERE/'results';OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(PARENT))
from core import make_selection,Handle
def main():
    spatial=np.load(PARENT/'sm3b_results/canonical_positions.npz');assets={};results=[]
    def load(p):
        assets[p.relative_to(ROOT).as_posix()]=hashlib.file_digest(p.open('rb'),'sha256').hexdigest();return np.load(p)
    for policy in ('topk','mtp'):
        source=PARENT/f'sm3c_results/{policy}_baseline_strict';features=[];masks={};memory={}
        for t in range(1,18):memory[t]=load(source/f'memory_f{t:03d}.npz')
        for f in range(17):
            t=f+1;frames=[0]+list(range(max(1,t-6),t));j=frames.index(f)
            features.append(memory[t]['memory'][j*4096:(j+1)*4096].reshape(4096,64).copy())
        for f in range(1,17):masks[f]=load(source/f'mask_g{f+1:03d}.npz')['masks']
        for layoutnum,layout in enumerate(('A_dense','B_union','E_gray','Original_history')):
            for width in (4,2):
                for unified in (0,1):
                    name=f'{policy}_{layout}_{width}_{unified}';fixture=OUT/f'{name}.bin'
                    with fixture.open('wb') as f:
                        f.write(struct.pack('<IIII',layoutnum,width,unified,int(policy=='mtp')));f.write(spatial['spatial'].astype('<f4').tobytes());f.write(spatial['temporal'].astype('<f4').tobytes())
                        for x in features:f.write(x.astype('<f4').tobytes())
                        for i in range(1,17):f.write(masks[i].astype(np.uint8).tobytes())
                    digest=hashlib.sha256();checks=0
                    with (OUT/f'{name}.log').open('wb') as log:
                        proc=subprocess.Popen([str(HERE/'build/replay_native.exe'),str(fixture),str(OUT/name)],stdout=subprocess.PIPE,stderr=log)
                        def read(count,dtype):
                            n=count*np.dtype(dtype).itemsize;b=proc.stdout.read(n);assert len(b)==n,(name,'truncated output');digest.update(b);return np.frombuffer(b,dtype=dtype)
                        for t in range(1,18):
                            frames=[0]+list(range(max(1,t-6),t))
                            for l in range(4):
                                for j,f in enumerate(frames):
                                    expected=np.flatnonzero(masks[f][l]).astype(np.uint32) if t>=7 and f and f!=t-1 else np.arange(4096,dtype=np.uint32)
                                    n=int(read(1,'<u4')[0]);ids=read(n,'<u4');value=read(n*64,'<f4').reshape(n,64);pos=read(n*64,'<f4').reshape(n,64)
                                    assert np.array_equal(ids,expected),(name,'IDs')
                                    actual=memory[t]['memory'][j*4096:(j+1)*4096].reshape(4096,64)[ids]
                                    referencepos=memory[t]['position'][j*4096:(j+1)*4096].reshape(4096,64)[ids]
                                    assert value.tobytes()==actual.tobytes(),(name,'feature')
                                    assert pos.tobytes()==referencepos.tobytes(),(name,'position');checks+=1
                        for f in range(1,17):
                            s=make_selection(Handle(1,'dense',f,1),masks[f],'A_dense' if layout=='Original_history' else layout)
                            for expected in (s.token_ids,*s.strict):
                                n=int(read(1,'<u4')[0]);assert np.array_equal(read(n,'<u4'),expected),(name,'precomputed offset')
                        assert not proc.stdout.read(1);assert proc.wait()==0
                    results.append(dict(case=name,policy=policy,layout=layout,storage_bytes=width,unified=unified,read_checks=checks,index_checks=80,status='PASS',native_output_sha256=digest.hexdigest()))
                    print(name,checks,'PASS',flush=True)
    with (OUT/'native_python_comparison.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=results[0]);w.writeheader();w.writerows(results)
    (OUT/'input_assets_sha256.json').write_text(json.dumps(assets,indent=2))
if __name__=='__main__':main()
