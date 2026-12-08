"""Out-of-band Windows working-set sampling; never part of formal CAT-01 timings."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import threading
import time
import torch
import bench

class MemoryCounters(ctypes.Structure):
    _fields_=[("cb",ctypes.c_ulong),("PageFaultCount",ctypes.c_ulong),
              ("PeakWorkingSetSize",ctypes.c_size_t),("WorkingSetSize",ctypes.c_size_t),
              ("QuotaPeakPagedPoolUsage",ctypes.c_size_t),("QuotaPagedPoolUsage",ctypes.c_size_t),
              ("QuotaPeakNonPagedPoolUsage",ctypes.c_size_t),("QuotaNonPagedPoolUsage",ctypes.c_size_t),
              ("PagefileUsage",ctypes.c_size_t),("PeakPagefileUsage",ctypes.c_size_t),
              ("PrivateUsage",ctypes.c_size_t)]

def rss():
    info=MemoryCounters()
    info.cb=ctypes.sizeof(info)
    ctypes.windll.kernel32.GetCurrentProcess.restype=ctypes.c_void_p
    ctypes.windll.psapi.GetProcessMemoryInfo.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_ulong]
    if not ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.windll.kernel32.GetCurrentProcess(),
             ctypes.byref(info),info.cb):
        raise OSError(ctypes.get_last_error())
    return info.WorkingSetSize,info.PrivateUsage

def main():
    p=argparse.ArgumentParser()
    p.add_argument("case_id")
    p.add_argument("strategy",choices=("D","Q","KV","H"))
    a=p.parse_args()
    if os.name!="nt":raise RuntimeError("Windows-only memory probe")
    bench.affinity_four()
    data=bench.load_case(a.case_id)
    torch.set_num_threads(4 if a.strategy=="D" else 1)
    with torch.no_grad():
        bench.execute(data,a.strategy)
        before=rss()
        samples=[]
        stop=threading.Event()
        def poll():
            while not stop.is_set():
                samples.append(rss())
                time.sleep(.001)
        thread=threading.Thread(target=poll,daemon=True)
        thread.start()
        try:
            _,_,timing=bench.execute(data,a.strategy)
        finally:
            stop.set();thread.join()
        after=rss()
    result=dict(case_id=a.case_id,strategy=a.strategy,samples=len(samples),
                baseline_rss_bytes=before[0],peak_sampled_rss_bytes=max([before[0],after[0]]+[x[0] for x in samples]),
                peak_rss_delta_bytes=max([before[0],after[0]]+[x[0] for x in samples])-before[0],
                baseline_private_bytes=before[1],
                peak_sampled_private_bytes=max([before[1],after[1]]+[x[1] for x in samples]),
                peak_private_delta_bytes=max([before[1],after[1]]+[x[1] for x in samples])-before[1],
                total_ms_with_sampler=timing["total_ms"],
                method="1 ms independent poll thread after warmup; diagnostic only, not formal latency")
    print(json.dumps(result))
if __name__=="__main__":main()
