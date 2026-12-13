"""Drive one existing native application job, preserving every result directory."""
import argparse, json, os
from pathlib import Path
import subprocess,time
HDC=r"D:/DevEco Studio/sdk/default/openharmony/toolchains/hdc.exe"
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--private",type=Path,required=True)
    p.add_argument("--kvr",type=Path,required=True)
    p.add_argument("--job",required=True)
    p.add_argument("--mode",choices=("A","Q100","Q75"),required=True)
    p.add_argument("--frames",type=int,default=8)
    p.add_argument("--diagnostics",action="store_true")
    p.add_argument("--video",default="dog")
    p.add_argument("--full-video",action="store_true")
    a=p.parse_args()
    raw=a.private/"results/raw"/a.job
    assert not raw.exists(),"completed or partial job evidence exists"
    queue=a.private/"artifacts/queue"
    archive=a.private/"plans"
    archive.mkdir(exist_ok=True)
    for prior in queue.iterdir():
        assert prior.is_dir()
        prior.rename(archive/(prior.name+"-"+str(time.time_ns())))
    job=queue/a.job
    job.mkdir()
    kind="precheck" if a.diagnostics else "profile"
    frames=(7,) if a.frames==8 else range(7,17)
    for f in frames:
        shape=f"S{f:02d}"
        if a.mode=="A":
            source=a.kvr/"artifacts/bundles/models/kvr/R0"/kind/(shape+".ms")
        else:
            arm="q100" if a.mode=="Q100" else "q75"
            folder=a.private/"export"/arm
            if a.diagnostics:folder=folder/"diagnostic"
            source=folder/shape/"model.ms"
        dest=job/"models/kvr/R0"/kind/(shape+".ms")
        dest.parent.mkdir(parents=True,exist_ok=True)
        os.link(source,dest)
    cache_tag="rcr04-baseline-dog18"
    if a.full_video:
        import hashlib
        bundle=a.kvr/"artifacts/bundles"/a.video
        manifest=json.loads((bundle/"manifest.json").read_bytes())
        assert manifest["status"]=="PASS" and manifest["sequence"]==a.video
        assert manifest["frame_count"]==a.frames
        cache_tag="rcr04-full-"+a.video
        checked=[]
        for entry in manifest["files"]:
            relative=Path(entry["path"])
            if relative.parts[0]!="inputs":continue
            source=bundle/relative
            with source.open("rb") as stream: digest=hashlib.file_digest(stream,"sha256").hexdigest()
            assert digest==entry["sha256"] and source.stat().st_size==4*__import__('math').prod(entry["shape"]),relative
            target=job/relative;target.parent.mkdir(parents=True,exist_ok=True)
            os.link(source,target)
            checked.append(dict(path=relative.as_posix(),sha256=digest,bytes=source.stat().st_size,shape=entry["shape"],dtype=entry["dtype"]))
        models=a.kvr/"artifacts/bundles/models"
        for source in [*models.glob("*.bin"),*models.glob("*.ms")]:
            target=job/"models"/source.name
            os.link(source,target)
        (a.private/"plans"/(a.job+"-input-check.json")).write_text(json.dumps(dict(video=a.video,frames=a.frames,files=checked),indent=2)+"\n")
    meta=dict(kind="kvr02_video",threads=4,cache_tag=cache_tag,kvr_mode="R0",
              kvr_kind=kind,frames=a.frames,write_diagnostics=a.diagnostics,shared_cache=True)
    (job/"suite.json").write_text(json.dumps(meta))
    (job/"suite.txt").write_text("RCR04 "+a.job)
    result=subprocess.run([HDC,"shell","aa force-stop com.example.efficientsam2; aa start -a Kvr02Ability -b com.example.efficientsam2"],
                          capture_output=True,text=True)
    assert "start ability successfully" in result.stdout,result.stdout+result.stderr
    start=time.monotonic()
    last=-1
    while time.monotonic()-start<(600+30*a.frames if a.full_video else 1200):
        if (raw/"app_error.txt").exists():raise RuntimeError((raw/"app_error.txt").read_text())
        if (raw/"probe.txt").exists():
            text=(raw/"probe.txt").read_text(errors="replace")
            if "KVR02_VIDEO_EXIT=1" in text:raise RuntimeError(text)
            expected=["video_report.txt","samples.csv"]
            if a.diagnostics:
                expected+=["diag_F07_curr.bin","diag_F07_curr_pos.bin","diag_F07_cond_pos.bin"]
                expected += [f"diag_F{f:02d}_{name}.bin" for f in range(a.frames)
                             for name in ("mask_logits","memory_bank","bank_entry_ptr")]
                expected += [f"diag_F07_{name}{layer}.bin" for layer in range(4)
                             for name in ("tail_pos_ids","tail_raw","tail_pos","smr_token_ids","block_ids")]
            else:
                expected += [f"diag_F{f:02d}_mask_logits.bin" for f in range(a.frames)]
            def complete_file(name):
                path=raw/name
                if not path.is_file():
                    return False
                if name.endswith("_mask_logits.bin"):
                    return path.stat().st_size==1024*1024*4
                return path.stat().st_size>0
            if "KVR02_VIDEO_EXIT=0" in text and all(complete_file(x) for x in expected):
                print("COMPLETE",a.job,flush=True);return
        count=len(list(raw.glob("*"))) if raw.exists() else 0
        if count!=last:
            print("PROGRESS",a.job,count,round(time.monotonic()-start),flush=True)
            last=count
        time.sleep(5)
    raise TimeoutError(a.job)
if __name__=="__main__":main()
