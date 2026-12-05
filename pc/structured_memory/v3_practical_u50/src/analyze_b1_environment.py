"""Publish process, scheduler, load, temperature and eight-CPU frequency observations."""
from pathlib import Path
import csv,re,json
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;RAW=ROOT/"results/raw/b1/cpu";OUT=ROOT/"results/b1"
def main():
    rows=[];process=[];notes=[]
    for p in sorted(RAW.glob("*/probe.txt")):
        text=p.read_text(encoding="utf-8",errors="replace")
        for m in re.finditer(r"CPU_FREQ stage=(\S+) cpu=(\d+) value=(\d+)",text):rows.append({"suite":p.parent.name,"stage":m.group(1),"cpu":int(m.group(2)),"khz":int(m.group(3))})
        for m in re.finditer(r"PROCESS stage=(\S+) vmrss_kb=(\d+) vmhwm_kb=(\d+) threads=(\d+)",text):process.append({"suite":p.parent.name,"stage":m.group(1),"vmrss_kb":int(m.group(2)),"vmhwm_kb":int(m.group(3)),"threads":int(m.group(4))})
        notes.append({"suite":p.parent.name,"temperature_permission_denied":"TEMP path=/sys/class/thermal/thermal_zone0/temp unavailable errno=13" in text,"loadavg_available":"LOADAVG stage=" in text,"proc_stat_available":"PROC_STAT stage=" in text,"scheduler_available":"SCHED stage=" in text,"frequency_observations":sum(r["suite"]==p.parent.name for r in rows)})
    for name,data in [("device_cpu_frequencies.csv",rows),("device_process_memory.csv",process),("device_observability.csv",notes)]:
        if not data:continue
        with (OUT/name).open("w",newline="",encoding="utf-8") as f:w=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator="\n");w.writeheader();w.writerows(data)
    summary={"temperature":"NOT_AVAILABLE_PERMISSION_DENIED","frequency":"application-visible scaling_cur_freq; no lock claim","loadavg":"available only where explicitly recorded","cpu_frequency_rows":len(rows),"process_rows":len(process)}
    (OUT/"environment_summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8");print(json.dumps(summary,indent=2))
if __name__=="__main__":main()
