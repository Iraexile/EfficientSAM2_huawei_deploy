"""Restore fixed real P1 states and measure spatial redundancy before candidate selection."""
import argparse
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "cfa00"))
import replay as cfa
from region_probe import region_map

N = 4096
CASES = {"dog": (0, 1), "drift-straight": (2,), "soapbox": (3,)}
FRAME = 7
IDS = torch.arange(N).reshape(64, 64)
CELLS = IDS.reshape(32, 2, 32, 2).permute(0,2,1,3).reshape(1024,4)

def arguments(experiment=False):
    parser = argparse.ArgumentParser()
    for name in ("workspace", "kvr01", "kvr011", "gt", "out"):
        parser.add_argument("--"+name, required=True, type=Path)
    if experiment:
        parser.add_argument("--diagnostics-only", action="store_true")
    return parser.parse_args()

def tune():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")

def load(args):
    replay = cfa.Replay(args.workspace)
    checkpoint = cfa.sha(args.workspace/"pc/checkpoints/sam2.1_hiera_tiny.pt")
    root = args.workspace/"pc/structured_memory/v3_practical_u50/src"
    identity = {key:cfa.sha(root/file) for key,file in
                (("adapter","davis_runtime.py"),("sampled_runtime","sampled_runtime.py"),
                 ("sampled_o1","sampled_o1.py"))}
    for movie, layers in CASES.items():
        capture = args.kvr01 if movie=="drift-straight" else args.kvr011
        data, manifest = cfa.load_case(capture,movie,FRAME)
        assert manifest["source_hashes"]["checkpoint"]==checkpoint
        assert all(manifest["source_hashes"][k]==v for k,v in identity.items())
        result, rows = replay.run(data,inspect=True)
        ma_check=cfa.differences(result,data["reference_ma_output"].reshape_as(result))
        assert ma_check["pass"]
        events=data["captured"]
        if isinstance(events,dict):
            events=events["events"]
        for layer, r in enumerate(rows):
            event,=[x for x in events if int(x["frame"])==FRAME and int(x["object_id"])==1 and int(x["layer"])==layer]
            assert (event["block_ids"]==r["block"]).all()
            assert cfa.differences(r["cross"],data[f"reference_cross_output_l{layer}"].reshape_as(r["cross"]))["pass"]
        manifest["ma_max_abs"] = ma_check["max_abs"]
        manifest["s64_layers_matched"] = 4
        masks,_=region_map(args.gt,movie,FRAME)
        pointers=data["memory"].shape[0]-28672
        for layer in layers:
            modules=replay.ma.layers[layer]
            yield movie,layer,rows[layer],modules,pointers,masks,manifest
        del data, rows, result, r

def pos_stats(x):
    return torch.quantile(x.float(),torch.tensor([.05,.50,.95,.99])).tolist()

def spatial(label,features,movie,layer):
    x=features.reshape(N,-1)
    query=torch.arange(N)
    near=query^1
    far=(query+2081)%N
    near_cos=F.cosine_similarity(x,x[near])
    far_cos=F.cosine_similarity(x,x[far])
    distance=(x-x[near]).norm(dim=1)
    return dict(video=movie,layer=layer,quantity=label,near_cos=pos_stats(near_cos),
                far_cos=pos_stats(far_cos),relative_near_l2=pos_stats(distance/x.norm(dim=1).clamp_min(1e-8)))

def main():
    args=arguments()
    tune()
    args.out.mkdir(parents=True,exist_ok=True)
    selected=torch.randperm(N,generator=torch.Generator().manual_seed(20261212))[:128]
    rows=[]; mass=[]; manifests={}
    for movie,layer,values,_,pointers,_,manifest in load(args):
        manifests[movie]=manifest
        for key in ("self_data","cross_data"):
            q,k,v,update,_=values[key]
            rows.append(spatial(key+"_q",q,movie,layer))
            rows.append(spatial(key+"_update",update,movie,layer))
        q,k,v,_,_=values["cross_data"]
        end=k.shape[2]-pointers
        recent=slice(end-N,end)
        rows += [spatial("recent_k",k[:,:,recent],movie,layer),
                 spatial("recent_v",v[:,:,recent],movie,layer)]
        p=torch.softmax(q[0,0,selected]@k[0,0].T*cfa.SCALE,dim=-1)[:,recent]
        for idx,pr in zip(selected,p):
            sorted_mass=pr.sort(descending=True).values
            mass.append(dict(video=movie,layer=layer,query=int(idx),
                recent_mass=float(pr.sum()), recent_only_top50_mass=float(sorted_mass[:2048].sum()/pr.sum()),
                recent_only_top75_mass=float(sorted_mass[:3072].sum()/pr.sum())))
        print(movie,layer,"data verified",flush=True)
    cfa.dump(args.out/"input_manifest.json",dict(cases=list(manifests.values()),layers=CASES,frame=FRAME))
    cfa.dump(args.out/"spatial.json",rows)
    cfa.write_csv(args.out/"query_recent_mass.csv",mass)

if __name__=="__main__":
    with torch.inference_mode():
        main()
