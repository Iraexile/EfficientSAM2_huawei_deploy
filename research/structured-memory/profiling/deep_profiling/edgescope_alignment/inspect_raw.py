from pathlib import Path
import csv
import json
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent


def rows(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


p31 = rows(ROOT / "pc/structured_memory/flash_attention/phase3_1/all_raw_samples.csv")
p31_sdpa = [r for r in p31 if r["layer_type"] == "SDPA"]
meta = defaultdict(list)
for r in p31_sdpa:
    key = (r["case"], r["round"], r["run"], r["variant"], r["abba_position"])
    meta[key].append(r)
print("P3.1 runs:")
for key, rr in sorted(meta.items()):
    print(key, Counter(r["phase"] for r in rr), "iterations", sorted({int(r["iteration"]) for r in rr}))

for relative in [
    "pc/p4/checkpoint2/device_results/c2-20261129-225817-slm/c2slm_dynamic_topk_f007_l0_qk/fine_calibration_samples.csv",
    "pc/p4/checkpoint2/device_results/c2-20261129-231626-schedule/schedule_dynamic_topk_f007_l0/fine_schedule_samples.csv",
    "pc/structured_memory_v2/vulkan/final_results/lifecycle_samples.csv",
    "pc/structured_memory_v2/vulkan/final_results/storage_samples.csv",
]:
    rr = rows(ROOT / relative)
    print("\n", relative, len(rr))
    for field in rr[0]:
        values = sorted({r[field] for r in rr})
        if len(values) <= 20:
            print(field, values)

inventory = {"p31_run_count": len(meta), "p31_sdpa_rows": len(p31_sdpa)}
(OUT / "raw_inspection.json").write_text(json.dumps(inventory, indent=2), encoding="utf-8")
