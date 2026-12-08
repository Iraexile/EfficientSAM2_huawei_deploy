"""Describe paired rounds within each fixed case. No population intervals."""
import csv
import json
from pathlib import Path
from statistics import median

def analyze(path):
    groups = {}
    for row in csv.DictReader(path.open()):
        groups.setdefault(row["mode"], []).append(row)
    assert len(groups) == 6
    for rows in groups.values():
        assert sorted(int(row["repeat"]) for row in rows) == list(range(6))
        rows.sort(key=lambda r: int(r["repeat"]))
    summary = {}
    for label, rows in groups.items():
        summary[label] = {k: median(float(r[k]) for r in rows) for k in rows[0] if k.endswith("_ms")}
    comparisons = {}
    for boundary in ("pv_ms", "total_ms"):
        def values(mode):
            return [float(r[boundary]) for r in groups[mode]]
        def difference(a, b):
            return [x-y for x, y in zip(values(a), values(b))]
        deltas = {
            "H2_tile": difference("q1_tile", "q4_tile"), "H2_run": difference("q1_run", "q4_run"),
            "H3_at_q1": difference("q1_tile", "q1_run"), "H3_at_q4": difference("q4_tile", "q4_run")}
        deltas["interaction_H3_q4_minus_q1"] = [x-y for x,y in zip(deltas["H3_at_q4"], deltas["H3_at_q1"])]
        if boundary == "total_ms":
            deltas["dense_minus_joint"] = difference("dense", "q4_run")
        comparisons[boundary] = {k: dict(median=median(v), minimum=min(v), maximum=max(v),
                                         positive=sum(x > 0 for x in v)) for k,v in deltas.items()}
    return dict(medians=summary, paired_ms=comparisons)

if __name__ == "__main__":
    import sys
    root = Path(sys.argv[1])
    cases = json.loads((root / "design.json").read_text())["selected"]
    result = {case: analyze(root / (case + ".csv")) for case in cases}
    (root / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    check = root / "fixed_tile_check.csv"
    if check.exists():
        rows = list(csv.DictReader(check.open()))
        followup = {}
        for case in cases:
            grouped = {mode: [float(r["total_ms"]) for r in rows if r["case_id"] == case and r["mode"] == mode]
                       for mode in ("tile", "fixed", "run")}
            assert all(len(v) == 6 for v in grouped.values())
            paired = {m: [x-y for x,y in zip(grouped[m], grouped["run"])] for m in ("tile", "fixed")}
            followup[case] = dict(median_ms={m: median(v) for m,v in grouped.items()},
                                  minus_run_ms={m: dict(median=median(v), minimum=min(v), maximum=max(v),
                                                       positive=sum(x > 0 for x in v)) for m,v in paired.items()})
        (root / "fixed_tile_summary.json").write_text(json.dumps(followup, indent=2) + "\n", encoding="utf-8")

