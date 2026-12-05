"""Launch B.1 ability, wait for queued suites, and retain every raw result."""
from pathlib import Path
import subprocess,time,sys
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;QUEUE=ROOT/"artifacts/b1_queue";RESULTS=ROOT/"results/raw/b1/cpu";HDC=Path("D:/DevEco Studio/sdk/default/openharmony/toolchains/hdc.exe")
def main():
    jobs=sorted(p.name for p in QUEUE.iterdir() if p.is_dir() and (p/"suite.txt").is_file())
    targets=subprocess.run([str(HDC),"list targets"],capture_output=True,text=True,check=True).stdout.splitlines();targets=[x.strip() for x in targets if x.strip() and x.strip()!="[Empty]"]
    if len(targets)!=1:raise RuntimeError(targets)
    if "--attach" not in sys.argv:
        start=subprocess.run([str(HDC),"-t",targets[0],"shell","aa force-stop com.example.efficientsam2; aa start -a Mvp05B1Ability -b com.example.efficientsam2"],capture_output=True,text=True)
        print(start.stdout+start.stderr,flush=True)
        if start.returncode or "start ability successfully" not in start.stdout:raise RuntimeError("B1 ability start failed")
    deadline=time.monotonic()+int(sys.argv[1]) if len(sys.argv)>1 else time.monotonic()+7200
    while time.monotonic()<deadline:
        done={n for n in jobs if (RESULTS/n/"probe.txt").is_file()};errors={n for n in jobs if (RESULTS/n/"app_error.txt").is_file()}
        print(f"B1_PROGRESS complete={len(done)}/{len(jobs)} app_errors={len(errors)} missing={sorted(set(jobs)-done)[:3]}",flush=True)
        if len(done)==len(jobs):break
        time.sleep(10)
    missing=[n for n in jobs if not (RESULTS/n/"probe.txt").is_file()]
    if missing:raise RuntimeError(f"missing suites: {missing}")
    failed=[]
    for n in jobs:
        probe=(RESULTS/n/"probe.txt").read_text(encoding="utf-8",errors="replace");kind="memory" if n=="memory_management" else "model";mark="MVP05_B1_MM_EXIT=0" if kind=="memory" else "MVP05_B1_EXIT=0"
        if mark not in probe or (RESULTS/n/"app_error.txt").exists():failed.append(n)
        if kind=="model" and ("violations=0" not in probe and "COMPARE_INT" not in probe):failed.append(n+"/no_validation")
    print(f"B1_QUEUE_FINISHED suites={len(jobs)} failed={failed}",flush=True)
    if failed:raise SystemExit(1)
if __name__=="__main__":main()
