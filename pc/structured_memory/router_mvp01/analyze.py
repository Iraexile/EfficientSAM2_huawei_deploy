"""Compute frozen early signal, paired DAVIS quality outcomes, and descriptive plots."""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SOURCE = Path(os.environ["ROUTER_ASSET_ROOT"]).resolve()
sys.path.insert(0, str(HERE/"private/deps"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import spearmanr

PHASE_B = SOURCE / "pc/structured_memory/v3_practical_u50/results/phase_b"
U75 = HERE / "private/raw/val/quality/U75-S64"
DAVIS = SOURCE / "pc/outputs/davis2017/DAVIS"
CONFIGS = ("E0", "U50-S64", "U75-S64")
SOURCE_DIRS = {
    "E0": PHASE_B/"raw/val/quality/E0",
    "U50-S64": PHASE_B/"raw/val/quality/U50-S64",
    "U75-S64": U75,
}
OUT = HERE / "evidence"
OUT.mkdir(exist_ok=True)
sha_file = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()

def read_quality(filename):
    return pd.concat([pd.read_csv(SOURCE_DIRS[c]/filename) for c in CONFIGS], ignore_index=True)

def csv_out(name, data):
    data.to_csv(OUT/name, index=False, lineterminator="\n", float_format="%.15g")

def mask_change(a, b):
    union = np.count_nonzero(a | b)
    if union == 0:
        return 0.0
    return float(1.0 - np.count_nonzero(a & b)/union)

def early_signal():
    rows = []
    names = [s.strip() for s in (DAVIS/"ImageSets/2017/val.txt").read_text().splitlines() if s.strip()]
    assert len(names) == 30
    manifest = pd.read_csv(SOURCE / "pc/structured_memory/v3_feasibility_first/manifests/dataset_manifest.csv").set_index("sequence")
    for seq in names:
        pred = PHASE_B/"predictions/val/E0"/seq
        ids = [int(x) for x in str(manifest.loc[seq, "first_frame_object_ids"]).split(";")]
        masks = {i: np.asarray(Image.open(pred/f"{i:05d}.png")) for i in range(1,7)}
        for oid in ids:
            for frame in range(2,7):
                a, b = masks[frame-1] == oid, masks[frame] == oid
                rows.append({"sequence":seq,"object_id":oid,"from_frame":frame-1,"to_frame":frame,
                             "change_1_minus_iou":mask_change(a,b),
                             "prev_empty":not bool(a.any()),"curr_empty":not bool(b.any())})
    df = pd.DataFrame(rows)
    assert df.groupby(["sequence","object_id"]).size().eq(5).all()
    assert df.groupby("sequence")["object_id"].nunique().sum() == 61
    csv_out("early_transitions.csv", df)
    per_object = df.groupby(["sequence","object_id"],as_index=False)["change_1_minus_iou"].mean()
    per_video = per_object.groupby("sequence")["change_1_minus_iou"].mean()
    return per_object, per_video

def longest_true(values):
    best = current = 0
    for value in values:
        current = current + 1 if value else 0
        best = max(best,current)
    return best

def main():
    early_object, early_video = early_signal()
    frames = read_quality("frame_metrics.csv")
    objects = read_quality("object_metrics.csv")
    videos = read_quality("video_metrics.csv")
    assert set(frames["config_id"]) == set(CONFIGS)
    counts = frames[frames.scope == "complete_video"].groupby(["config_id","sequence"])["object_id"].nunique()
    assert len(counts) == 90 and counts.groupby("config_id").sum().eq(61).all()
    frame_counts = frames[frames.scope == "complete_video"].groupby("sequence")["frame"].max().astype(int)+1
    full = frames[frames.scope == "complete_video"].copy()
    full["official_scope"] = full["frame"].ge(1) & full["frame"].lt(full["sequence"].map(frame_counts)-1)
    full["f7_active_scope"] = full["frame"].ge(7)
    csv_out("frame_quality.csv",full)
    csv_out("object_quality.csv",objects)
    csv_out("video_quality.csv",videos)
    per_video = []
    frame_f7 = frames[frames.scope == "f7_to_end"]
    frame_pivot = frame_f7.pivot_table(index=["sequence","frame"],columns="config_id",values="J&F",aggfunc="mean").sort_index()
    object_f7 = objects[objects.scope == "f7_to_end"]
    object_pivot = object_f7.pivot(index=["sequence","object_id"],columns="config_id",values="J&F-Mean")
    official = objects[objects.scope == "official_semisupervised"]
    official_macro = official.groupby("config_id")["J&F-Mean"].mean().to_dict()
    f7_macro = object_f7.groupby("config_id")["J&F-Mean"].mean().to_dict()
    for seq in early_video.index:
        obj = object_pivot.loc[seq]
        frame = frame_pivot.loc[seq]
        video_jf = {c:float(obj[c].mean()) for c in CONFIGS}
        u50_minus_e0 = (frame["U50-S64"]-frame["E0"]).to_numpy()
        e0_minus_u50 = -u50_minus_e0
        nframes = int(frame_counts[seq])
        per_video.append({
            "sequence":seq,"objects":len(obj),"frames":nframes,
            "early_change":float(early_video.loc[seq]),
            "E0_f7_jf":video_jf["E0"],"U50_f7_jf":video_jf["U50-S64"],
            "U75_f7_jf":video_jf["U75-S64"],
            "E0_minus_U50_f7_jf":video_jf["E0"]-video_jf["U50-S64"],
            "U75_minus_U50_f7_jf":video_jf["U75-S64"]-video_jf["U50-S64"],
            "E0_minus_U75_f7_jf":video_jf["E0"]-video_jf["U75-S64"],
            "worst_frame_E0_minus_U50_jf":float(np.max(e0_minus_u50)),
            "worst_frame_id":int(frame.index[np.argmax(e0_minus_u50)]),
            "max_consecutive_U50_regression_gt_1pp":longest_true(u50_minus_e0 < -0.01),
        })
    video_df = pd.DataFrame(per_video).sort_values("sequence")
    assert len(video_df)==30 and int(video_df.objects.sum())==61
    csv_out("paired_video.csv",video_df)
    merged_object = object_pivot.reset_index().merge(early_object.rename(columns={"change_1_minus_iou":"early_change"}),on=["sequence","object_id"])
    merged_object["E0_minus_U50_f7_jf"]=merged_object["E0"]-merged_object["U50-S64"]
    merged_object["U75_minus_U50_f7_jf"]=merged_object["U75-S64"]-merged_object["U50-S64"]
    csv_out("paired_object.csv",merged_object)
    x = video_df.early_change.to_numpy(dtype=float)
    y = video_df.E0_minus_U50_f7_jf.to_numpy(dtype=float)
    rho = float(spearmanr(x,y).statistic)
    rng = np.random.default_rng(20261207)
    samples = []
    for _ in range(10000):
        indices = rng.integers(0,len(x),len(x))
        statistic = spearmanr(x[indices],y[indices]).statistic
        if np.isfinite(statistic):
            samples.append(float(statistic))
    ci = np.quantile(samples,[0.025,0.975]).tolist()
    result = {
        "status":"PASS","coverage":{"videos":30,"objects":61,"total_frames":int(frame_counts.sum()),
               "frame_quality_rows":len(full),"early_transitions":305,"video_n":len(x)},
        "primary":{"definition":"F7+ video object-macro E0 minus U50 J&F; positive=sparsification loss",
                   "spearman_rho":rho,"bootstrap_valid":len(samples),"bootstrap_invalid":10000-len(samples),
                   "bootstrap_ci95":ci,"bootstrap_seed":20261207,"bootstrap_resamples":10000},
        "official_semi_supervised_object_macro_jf":{k:float(v) for k,v in official_macro.items()},
        "f7_object_macro_jf":{k:float(v) for k,v in f7_macro.items()},
        "video_macro_f7_jf":{c:float(video_df[c+"_f7_jf"].mean()) for c in ("E0","U50","U75")},
        "positive_loss_videos":int(np.count_nonzero(y>0)),
        "loss_gt_1pp_videos":int(np.count_nonzero(y>0.01)),
        "u75_positive_recovery_videos":int(np.count_nonzero(video_df.U75_minus_U50_f7_jf>0)),
        "u75_worse_than_e0_videos":int(np.count_nonzero(video_df.E0_minus_U75_f7_jf>0)),
        "max_loss_video":video_df.sort_values("E0_minus_U50_f7_jf",ascending=False).iloc[0].to_dict(),
        "max_worst_frame_video":video_df.sort_values("worst_frame_E0_minus_U50_jf",ascending=False).iloc[0].to_dict(),
        "source_csv_sha256":{c:{name:sha_file(SOURCE_DIRS[c]/name) for name in ("frame_metrics.csv","object_metrics.csv","video_metrics.csv","official_global.csv")} for c in CONFIGS},
    }
    (OUT/"statistics.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,default=float)+"\n",encoding="utf-8")
    fig,ax=plt.subplots(figsize=(8,5))
    points=ax.scatter(x,y*100,c=video_df.U75_minus_U50_f7_jf.to_numpy()*100,cmap="coolwarm",edgecolors="black",s=45)
    fig.colorbar(points,ax=ax,label="U75 - U50 F7+ J&F (percentage points)")
    ax.axhline(0,color="gray",linewidth=1)
    ax.set_xlabel("Early predicted-mask change (F1-F6)")
    ax.set_ylabel("F7+ E0 - U50 J&F (percentage points)")
    ax.set_title(f"Val 30 videos; Spearman rho={rho:.3f}, 95% bootstrap CI [{ci[0]:.3f}, {ci[1]:.3f}]")
    for _,r in video_df.nlargest(5,"E0_minus_U50_f7_jf").iterrows():
        ax.annotate(r["sequence"],(r["early_change"],100*r["E0_minus_U50_f7_jf"]),xytext=(4,4),textcoords="offset points",fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT/"early_signal_scatter.png",dpi=180)
    plt.close(fig)
    ordered=video_df.sort_values("E0_minus_U50_f7_jf",ascending=False)
    fig,(ax1,ax2)=plt.subplots(2,1,figsize=(13,8),sharex=True)
    xpos=np.arange(len(ordered))
    for c,label,color in (("E0","E0","#333333"),("U50","U50","#e07a2d"),("U75","U75","#2b83ba")):
        ax1.plot(xpos,ordered[c+"_f7_jf"]*100,label=label,color=color,marker=".",linewidth=1)
    ax1.set_ylabel("F7+ video J&F (%)"); ax1.legend(ncol=3)
    ax2.bar(xpos,ordered.worst_frame_E0_minus_U50_jf*100,color="#e07a2d",label="Worst frame E0-U50")
    ax2.plot(xpos,ordered.U75_minus_U50_f7_jf*100,color="#2b83ba",marker=".",label="U75-U50 mean recovery")
    ax2.axhline(0,color="gray",linewidth=1)
    ax2.set_ylabel("Percentage points"); ax2.legend(ncol=2)
    ax2.set_xticks(xpos,ordered.sequence,rotation=90,fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT/"budget_tail.png",dpi=180)
    plt.close(fig)
    print(json.dumps({k:v for k,v in result.items() if k not in ("source_csv_sha256","max_loss_video","max_worst_frame_video")},ensure_ascii=False))

if __name__=="__main__":
    main()
