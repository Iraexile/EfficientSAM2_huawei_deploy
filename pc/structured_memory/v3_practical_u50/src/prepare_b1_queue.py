"""Create resumable B.1 suites; large model/input files are hard-linked locally."""
from __future__ import annotations
import argparse,json,os,shutil
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;WORKSPACE=ROOT.parents[2]
MODELS=ROOT/"artifacts/b1_models";LEGACY=ROOT/"artifacts/models";QUEUE=ROOT/"artifacts/b1_queue";RESULTS=ROOT/"results/raw/b1/cpu"
CASES=["bike_f07_o0","blackswan_f25_o0","dogsjump_f33_o2","cows_f52_o0"]
KERNELS=["query_sampling","score_k_projection_rope","s64_qk","softmax","block_mass_reduction","top128","dynamic_id_conversion","gather_pack","compact_cross_attention","selector_combined","self_attention","ffn"]
def remove_readonly(func,path,exc):
    Path(path).chmod(0o666);func(path)
def rmtree(path):
    shutil.rmtree(path,onexc=remove_readonly)
def link(src,dst):
    dst.parent.mkdir(parents=True,exist_ok=True)
    if dst.exists():return
    try:os.link(src,dst)
    except OSError:shutil.copy2(src,dst)
def add_model(suite,name,source):
    dest=suite/"models"/name;dest.mkdir(parents=True,exist_ok=True)
    for p in source.iterdir():
        if p.is_file() and (p.name in {"model.ms","case.txt"} or p.name.startswith(("input_","in_","ref_","alternate_","out_"))):link(p,dest/p.name)
def suite(name,kind="model",warmup=2,formal=20):
    root=QUEUE/name;root.mkdir(parents=True,exist_ok=True)
    (root/"suite.txt").write_text("",encoding="utf-8");(root/"suite.json").write_text(json.dumps({"kind":kind,"warmup":warmup,"formal":formal,"threads":4},indent=2)+"\n",encoding="utf-8");return root
def append(root,line):
    with (root/"suite.txt").open("a",encoding="utf-8",newline="\n") as f:f.write(line+"\n")
def main():
    p=argparse.ArgumentParser();p.add_argument("--resume",action="store_true");p.add_argument("--only",default="");p.add_argument("--no-memory",action="store_true");a=p.parse_args()
    if QUEUE.exists() and not a.resume:rmtree(QUEUE)
    QUEUE.mkdir(parents=True,exist_ok=True);created=[]
    def want(name):return not a.only or a.only in name
    def fresh(name,kind="model",warmup=2,formal=20):
        if not want(name) or (a.no_memory and name.startswith("memory_") and name!="memory_management"):return None
        if a.resume and (RESULTS/name/"probe.txt").is_file():
            if (QUEUE/name).exists():rmtree(QUEUE/name)
            return None
        if (QUEUE/name).exists():rmtree(QUEUE/name)
        created.append(name);return suite(name,kind,warmup,formal)
    # One smoke suite per case prebuilds and validates every layer/graph before formal use.
    for case in CASES:
        name=f"smoke_{case}";s=fresh(name,warmup=0,formal=1)
        if s:
            for layer in range(4):
                for graph in KERNELS+["p0","p1"]:
                    model=f"L{layer}_{graph}";add_model(s,model,MODELS/case/f"L{layer}"/graph);append(s,f"MODEL {model} models/{model}");append(s,f"JOB smoke 0 0 {model}")
    for case in CASES:
        for layer in range(4):
            name=f"kernels_{case}_L{layer}";s=fresh(name)
            if s:
                for graph in KERNELS:
                    model=graph;add_model(s,model,MODELS/case/f"L{layer}"/graph);append(s,f"MODEL {model} models/{model}");append(s,f"JOB kernels 0 0 {model}")
            name=f"p01_{case}_L{layer}";s=fresh(name,warmup=2,formal=10)
            if s:
                for graph in ["p0","p1"]:
                    model=graph;add_model(s,model,MODELS/case/f"L{layer}"/graph);append(s,f"MODEL {model} models/{model}")
                for rnd in range(1,4):
                    for pos,model in enumerate(["p0","p1","p1","p0"]):append(s,f"JOB p0_p1 {rnd} {pos} {model}")
            for graph in ["p0","p1"]:
                name=f"memory_{case}_L{layer}_{graph}";s=fresh(name,warmup=0,formal=1)
                if s:
                    add_model(s,graph,MODELS/case/f"L{layer}"/graph);append(s,f"MODEL {graph} models/{graph}");append(s,f"JOB memory 0 0 {graph}")
    for case in CASES:
        name=f"variability_{case}";s=fresh(name,warmup=2,formal=10)
        if s:
            for graph in ["A0","A3"]:
                model=graph.lower();add_model(s,model,LEGACY/case/graph);append(s,f"MODEL {model} models/{model}")
            for rnd in range(1,4):
                for pos,model in enumerate(["a0","a3","a3","a0"]):append(s,f"JOB a0_a3 {rnd} {pos} {model}")
    name="modules_legacy";s=fresh(name,warmup=2,formal=10)
    if s:
        for name,src in [("image_encoder",WORKSPACE/"pc/device_vectors/image_encoder_000"),("mask_decoder",WORKSPACE/"pc/device_vectors/samheads_005"),("memory_encoder",WORKSPACE/"pc/device_vectors/memenc_006")]:
            add_model(s,name,src);link(WORKSPACE/"pc/outputs/ms"/{"image_encoder":"image_encoder.ms","mask_decoder":"samheads_track.ms","memory_encoder":"memenc_sigmoid.ms"}[name],s/"models"/name/"model.ms");append(s,f"MODEL {name} models/{name}");append(s,f"JOB modules 0 0 {name}")
        for case in CASES:
            model="memory_attention_"+case;add_model(s,model,LEGACY/case/"A3");append(s,f"MODEL {model} models/{model}");append(s,f"JOB modules 0 0 {model}")
    name="memory_management";s=fresh(name,"memory",2,30)
    if s:
        for p in (ROOT/"artifacts/b1_memory").iterdir():
            if p.is_file():link(p,s/p.name)
    (QUEUE/"created.json").write_text(json.dumps({"status":"PASS","created":created,"resume":a.resume},indent=2)+"\n",encoding="utf-8");print(json.dumps({"suites":len(created),"names":created},indent=2))
if __name__=="__main__":main()
