"""Execute every preregistered real-replay ABBA pair without changing the matrix."""
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results/raw/phase_a/cpu"
CASES = ["bike_f07_o0", "blackswan_f25_o0", "dogsjump_f33_o2", "cows_f52_o0"]
PAIRS = [("A0", "A1"), ("A0", "A2"), ("A0", "A3"), ("A2", "A3")]


def completed_pair(tag):
    jobs = sorted(RESULTS.glob(f"{tag}_r*"))
    if not jobs:
        return False
    if len(jobs) != 12:
        raise RuntimeError(f"Partial pair requires inspection, not overwrite: {tag}, jobs={len(jobs)}")
    for job in jobs:
        probe = job.joinpath("probe.txt").read_text(encoding="utf-8", errors="replace")
        required = ["MVP05_CPU_EXIT=0", "violations=0", "nonfinite=0", "phase=formal iteration=9",
                    "BUILD backend=CPU fp16=false threads=4 status=0", "HARDWARE_EXECUTION backend=CPU"]
        if any(token not in probe for token in required):
            raise RuntimeError(f"Invalid completed pair evidence: {job}")
        if "__A3" in job.name and "DYNAMIC_ID_CHECK same_build=1 sequence=primary_alternate_primary primary_alternate_output_different=1 restored_primary_pass=1" not in probe:
            raise RuntimeError(f"Missing dynamic-ID evidence: {job}")
        if any(not job.joinpath(name).is_file() for name in ("samples.csv", "output_0.bin")) or job.joinpath("app_error.txt").exists():
            raise RuntimeError(f"Incomplete completed pair artifacts: {job}")
    return True


for case in CASES:
    for a, b in PAIRS:
        tag = f"{case}_{a.lower()}_{b.lower()}"
        if completed_pair(tag):
            print(f"SKIP_COMPLETE_PAIR case={case} pair={a}/{b} tag={tag}", flush=True)
            continue
        print(f"START_PAIR case={case} pair={a}/{b} tag={tag}", flush=True)
        subprocess.run([sys.executable, str(HERE / "run_cpu_queue.py"),
                        "--cases", f"{case}/{a},{case}/{b}", "--pair", "--tag", tag,
                        "--rounds", "3", "--warmup", "2", "--samples", "10"], check=True)
        print(f"END_PAIR case={case} pair={a}/{b}", flush=True)
print("ALL_MVP05_PAIRS_PASS", flush=True)
