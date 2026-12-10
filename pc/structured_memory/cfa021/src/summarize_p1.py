"""Aggregate CFA-02.1 corrected P1 evidence without changing source rows."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def read(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def mean(values):
    return float(np.mean(values)) if values else None


def aggregate(rows, keys, ratio_key="ratio", planning_key="planning_ms"):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    result = []
    for key, items in sorted(groups.items()):
        record = dict(zip(keys, key))
        record.update(n=len(items), mean_ratio=mean([float(row[ratio_key]) for row in items]),
                      mean_planning_ms=mean([float(row[planning_key]) for row in items]) if planning_key in items[0] else None,
                      mean_logical_tokens=mean([float(row["logical_tokens"]) for row in items]) if "logical_tokens" in items[0] else None,
                      mean_kv_load_tokens=mean([float(row["kv_load_tokens"]) for row in items]) if "kv_load_tokens" in items[0] else None)
        result.append(record)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--p1", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    states = read(args.p1 / "b_state_corrected.csv")
    sensitivity = read(args.p1 / "b_sensitivity.csv")
    fixed = read(args.p1 / "fixed_corrected.csv")
    result = {
        "state_by_tau_g_method": aggregate(states, ["tau", "g", "method"]),
        "sensitivity_by_atom_key_method": aggregate(sensitivity, ["atom", "key_size", "method"], planning_key="planning_ms_total"),
        "fixed_by_key_tau_query_shape": aggregate(fixed, ["key_size", "tau", "query_h", "query_w"]),
        "correction": json.loads((args.p1 / "p1_summary.json").read_text(encoding="utf-8")),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes((json.dumps(result, indent=2) + "\n").encode("utf-8"))
    print(json.dumps(result["state_by_tau_g_method"], indent=2))
    print(json.dumps(result["sensitivity_by_atom_key_method"], indent=2))


if __name__ == "__main__":
    main()
