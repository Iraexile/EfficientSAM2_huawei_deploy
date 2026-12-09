"""Render CFA-01 scientific figures from archived public data."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np

E=Path(__file__).resolve().parent/"evidence"
OUT=E/"figures"
OUT.mkdir(exist_ok=True)

def load(name):
    return json.loads((E/(name+".json")).read_text(encoding="utf-8"))

def rows(name):
    with (E/(name+".csv")).open(newline="",encoding="utf-8") as f:
        yield from csv.DictReader(f)

def maps():
    all_maps=load("maps")
    for video in ("bike-packing","soapbox"):
        selected=sorted([r for r in all_maps if r["video"]==video and r["frame"]==8 and r["size"]==4],
                        key=lambda r:r["layer"])
        fig,axes=plt.subplots(4,4,figsize=(8,7),layout="constrained")
        vmax=max(np.max(r["tile_probability_mean"]) for r in selected)*100
        for layer,row in enumerate(selected):
            for col,tile in enumerate((0,5,10,15)):
                ax=axes[layer,col]
                data=np.reshape(row["tile_probability_mean"][tile],(16,16))*100
                img=ax.imshow(data,vmin=0,vmax=vmax,cmap="magma")
                if col==0:
                    ax.set_ylabel(f"Layer {layer}")
                if layer==0:
                    ax.set_title(f"Query tile ({tile//4},{tile%4})")
                ax.set_xticks([])
                ax.set_yticks([])
        fig.colorbar(img,ax=axes,label="Mean probability mass per 4×4 Key Block (%)",shrink=.8)
        fig.suptitle(f"{video}, F08 · sampled Query-region → Key-space dependency")
        fig.savefig(OUT/f"{video}_dependency.png",dpi=165)
        plt.close(fig)

def union():
    records=[r for r in rows("tile") if r["video"]=="bike-packing" and r["frame"]=="8"
             and r["size"]=="4" and r["threshold"]=="0.95"]
    fig,axes=plt.subplots(2,4,figsize=(9,4.7),layout="constrained")
    for layer in range(4):
        data=sorted((r for r in records if int(r["layer"])==layer),key=lambda r:int(r["tile"]))
        for row,field in enumerate(("union","intersection")):
            ax=axes[row,layer]
            mat=np.array([int(r[field]) for r in data]).reshape(4,4)
            image=ax.imshow(mat,vmin=0,vmax=256,cmap="viridis")
            for y in range(4):
                for x in range(4):
                    ax.text(x,y,str(mat[y,x]),ha="center",va="center",fontsize=8,
                            color="white" if mat[y,x]<140 else "black")
            ax.set_xticks([])
            ax.set_yticks([])
            if row==0: ax.set_title(f"Layer {layer}")
            if layer==0: ax.set_ylabel(field.capitalize())
    fig.colorbar(image,ax=axes,label="4×4 Key Blocks, out of 256",shrink=.82)
    fig.suptitle("bike-packing F08 · 95% support union and intersection per Query tile")
    fig.savefig(OUT/"tile_union_intersection.png",dpi=165)
    plt.close(fig)

def failures():
    selected=load("summary")["counterexamples"]
    lookup={(r["video"],r["frame"],r["layer"],r["query"]):r for r in rows("query")
            if r["size"]=="4" and r["threshold"]=="0.95"}
    cases=[]
    candidates={(r["video"],r["frame"],r["layer"],r["query"]):r for r in rows("pair")
                if r["size"]=="4" and r["support"]=="0.95" and r["relation"]=="adjacent"
                and float(r["cosine"])>=.95
                and (r["video"],r["frame"],r["layer"],r["other"]) in lookup}
    for layer in range(4):
        matches=sorted((x for x in candidates.values() if int(x["layer"])==layer),
                       key=lambda x:float(x["jaccard"]))
        if matches:cases.append(matches[0])
    if not cases:
        return
    fig,axes=plt.subplots(1,len(cases),figsize=(3*len(cases),3.6),squeeze=False,layout="constrained")
    palette=ListedColormap(["#e2e8f0","#2563eb","#d97706","#15803d"])
    for ax,row in zip(axes[0],cases):
        primary=(row["video"],row["frame"],row["layer"])
        canvas=np.zeros(256,dtype=int)
        for flag,qid in ((1,row["query"]),(2,row["other"])):
            ids=np.fromstring(lookup[(*primary,qid)]["block_ids"],sep=" ",dtype=int)
            canvas[ids]+=flag
        ax.imshow(canvas.reshape(16,16),cmap=palette,vmin=0,vmax=3)
        ax.set_title(f'{primary[0]} F{primary[1]} L{primary[2]}\n'
                     f'cos {float(row["cosine"]):.3f}, J {float(row["jaccard"]):.3f}',fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("High-cosine adjacent queries · independently ranked 95% Key Block support\n"
                 "Blue: first row only · Orange: second only · Green: both")
    fig.savefig(OUT/"support_counterexamples.png",dpi=165)
    plt.close(fig)

def strategies():
    data=[r for r in load("summary")["strategies"] if r["size"]=="4"]
    fig,axes=plt.subplots(1,2,figsize=(10,4.4),layout="constrained")
    for ax,metric,label in zip(axes,("mass","error_over_residual"),("Retained attention mass","Projected error / pre-Self state norm")):
        for offset,tag,color in zip((-.27,-.09,.09,.27),("global","region","temporal","query_oracle"),
                                    ("#64748b","#2563eb","#c2410c","#15803d")):
            rows=sorted((r for r in data if r["strategy"]==tag),key=lambda r:r["layer"])
            med=np.array([r[metric]["p50"] for r in rows])
            lower=np.array([r[metric]["p05"] for r in rows])
            upper=np.array([r[metric]["p95"] for r in rows])
            ax.errorbar(np.arange(4)+offset,med,yerr=[med-lower,upper-med],fmt="o",color=color,
                        capsize=3,label=tag.replace("_"," "))
        ax.set_xticks(range(4),["L0","L1","L2","L3"])
        ax.set_ylabel(label)
        ax.grid(axis="y",alpha=.25)
    axes[0].legend(fontsize=8,loc="lower right")
    fig.suptitle("F08, six videos · 1,024 Key Tokens per query · median and P05–P95")
    fig.savefig(OUT/"matched_budget.png",dpi=165)
    plt.close(fig)

if __name__=="__main__":
    maps()
    union()
    failures()
    strategies()
