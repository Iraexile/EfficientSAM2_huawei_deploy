"""Verify CPU Flash dispatch for every archived SDPA shape."""
import csv
import json
from pathlib import Path
import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa

def main():
    path=Path(__file__).resolve().parent/"evidence"
    torch.set_num_threads(4)
    with (path/"timing.csv").open(newline="",encoding="utf-8") as stream:
        shapes=sorted({(int(r["nq"]),int(r["nk"])) for r in csv.DictReader(stream) if r["choice"]!="shared"})
    results=[]
    for nq,nk in shapes:
        q=torch.zeros((1,1,nq,256))
        k=torch.zeros((1,1,nk,256))
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profiler:
            sdpa(q,k,k)
        operators=[e.key for e in profiler.key_averages() if "attention" in e.key]
        assert "aten::_scaled_dot_product_flash_attention_for_cpu" in operators,operators
        results.append(dict(nq=nq,nk=nk,operators=operators))
    (path/"dispatch.json").write_text(json.dumps({
        "probe":"matching FP32 CPU shapes after timing, zero values, independent K/V in timing",
        "shapes":results},indent=2)+"\n",encoding="utf-8")

if __name__=="__main__":
    with torch.inference_mode():
        main()
