"""Run each P0/P1 memory suite in a genuinely fresh signed-app process."""
from pathlib import Path
import subprocess,sys
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
CASES=["bike_f07_o0","blackswan_f25_o0","dogsjump_f33_o2","cows_f52_o0"]
def main():
    for case in CASES:
        for layer in range(4):
            for mode in ["p0","p1"]:
                name=f"memory_{case}_L{layer}_{mode}"
                if (ROOT/"results/raw/b1/cpu"/name/"probe.txt").is_file():continue
                subprocess.run([sys.executable,str(HERE/"prepare_b1_queue.py"),"--only",name],check=True)
                subprocess.run([sys.executable,str(HERE/"run_b1_device.py"),"600"],check=True)
                print("B1_FRESH_PROCESS_PASS",name,flush=True)
if __name__=="__main__":main()
