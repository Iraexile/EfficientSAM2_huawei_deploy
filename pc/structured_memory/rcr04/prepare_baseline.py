"""Prepare one fresh baseline job from the frozen existing KVR input bundle."""
from pathlib import Path
import argparse,hashlib,json,os

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--private",type=Path,required=True)
    p.add_argument("--kvr",type=Path,required=True)
    a=p.parse_args()
    bundle=a.kvr/"artifacts/bundles/dog"
    manifest=json.loads((bundle/"manifest.json").read_bytes())
    assert manifest["status"]=="PASS" and manifest["sequence"]=="dog"
    queue=a.private/"artifacts/queue/baseline_dog18"
    assert not queue.exists(),"existing job must be preserved"
    queue.mkdir(parents=True)
    def link(source,relative):
        target=queue/relative
        target.parent.mkdir(parents=True,exist_ok=True)
        os.link(source,target)
    for entry in manifest["files"]:
        relative=Path(entry["path"])
        if relative.parts[0]!="inputs" or int(relative.parts[1][1:])>=18:
            continue
        source=bundle/relative
        with source.open("rb") as f:
            assert hashlib.file_digest(f,"sha256").hexdigest()==entry["sha256"],relative
        link(source,relative)
    models=a.kvr/"artifacts/bundles/models"
    sources=[*models.glob("*.bin"),*models.glob("*.ms"),*(models/"kvr/R0/profile").glob("S*.ms")]
    for source in sources:
        link(source,Path("models")/source.relative_to(models))
    meta=dict(kind="kvr02_video",threads=4,cache_tag="rcr04-baseline-dog18",kvr_mode="R0",
              kvr_kind="profile",frames=18,write_diagnostics=False,shared_cache=True)
    (queue/"suite.json").write_text(json.dumps(meta)+"\n",encoding="utf-8")
    (queue/"suite.txt").write_text("RCR04 baseline dog F0-F17\n",encoding="utf-8")
    print("Prepared new baseline; run the existing application through the local server")
if __name__=="__main__":main()
