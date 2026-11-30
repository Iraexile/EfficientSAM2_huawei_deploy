from pathlib import Path
import numpy as np,torch,json,hashlib,sys
H=Path(__file__).resolve().parent;R=H.parents[2];A=H/'assets';A.mkdir(exist_ok=True)
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.set_float32_matmul_precision('highest');device='cuda' if torch.cuda.is_available() else 'cpu'
def store(folder,name,x):
 x=np.ascontiguousarray(x,dtype='<f4').reshape(-1);names=[]
 for j,start in enumerate(range(0,x.size,8*1024*1024)):
  p=folder/f'{name}_{j}.bin';x[start:start+8*1024*1024].tofile(p);names.append(p.name)
 return names
def case(name,a,b,ref,trans,scale,origin):
 folder=A/name;folder.mkdir(exist_ok=True);M,K=a.shape;N=b.shape[0] if trans else b.shape[1]
 files={n:store(folder,n,x) for n,x in [('a',a),('b',b),('ref',ref)]}
 (folder/'calibration.txt').write_text(f'{M} {N} {K} {trans} {scale}\n'+'\n'.join(' '.join(files[n]) for n in ('a','b','ref'))+'\n')
 meta=dict(name=name,M=M,N=N,K=K,transB=trans,scale=scale,origin=origin,reference_device=device,TF32=False,files=['calibration.txt']+sum(files.values(),[]));(folder/'meta.json').write_text(json.dumps(meta,indent=2));return meta
rows=[]
for name in ('dynamic_topk_f007_l0','dynamic_mtp_f007_l1'):
 source=R/'pc/structured_memory/gpu_fine_profile/dynamic_models'/name;status=json.loads((source/'status.json').read_text());nk=status['N_k_p'];q=np.fromfile(source/'input_0.bin','<f4').reshape(4096,256);k=np.fromfile(source/'input_1.bin','<f4').reshape(nk,256);v=np.fromfile(source/'input_2.bin','<f4').reshape(nk,256)
 with torch.inference_mode():
  qt=torch.from_numpy(q).to(device);kt=torch.from_numpy(k).to(device);vt=torch.from_numpy(v).to(device);score=qt@kt.T*.0625;prob=score.softmax(-1);out=prob@vt
 rows.append(case(name+'_qk',q,k,score.cpu().numpy(),1,.0625,name));rows.append(case(name+'_pv',prob.cpu().numpy(),v,out.cpu().numpy(),0,1.,name))
 print('Prepared',name,flush=True)
# Equal MNK, varied output tile count / reduction length. Inputs exactly dyadic, independent oracle.
rng=np.random.default_rng(402)
for N,K in [(8192,256),(4096,512),(2048,1024),(1024,2048),(512,4096),(256,8192)]:
 M=4096;a=(rng.integers(-8,9,(M,K)).astype(np.float32)/256);bt=(rng.integers(-8,9,(N,K)).astype(np.float32)/256)
 with torch.inference_mode():ref=(torch.from_numpy(a).to(device)@torch.from_numpy(bt).to(device).T).cpu().numpy()
 for trans in (0,1):rows.append(case(f'shape_m{M}_n{N}_k{K}_t{trans}',a,bt if trans else bt.T,ref,trans,1.,'synthetic_equal_FLOPs'))
(H/'asset_index.json').write_text(json.dumps(rows,indent=2));print('Cases',len(rows))
