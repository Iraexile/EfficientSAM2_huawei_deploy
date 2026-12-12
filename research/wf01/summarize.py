"""Summarize saved WF-01 turns and recompute the frozen ABBA slice."""
import argparse
import csv
from decimal import Decimal
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT / "evidence"
REVIEW_LABELS = {"W0": "M", "W1": "N", "W2": "L"}
CRITICAL = {1, 2, 3, 7, 8, 9, 10, 11}
RULE_FILES = {"state.md", "gacp-README.md", "gacp-bootstrap.json", "gacp-project.json", "gacp-context.md"}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def abba():
    text = (EVIDENCE / "inputs/evidence.txt").read_text(encoding="utf-8")
    rows = list(csv.DictReader(text[text.index('"slot"'):].splitlines()))
    assert [row["choice"] for row in rows] == ["shared", "r75", "r75", "shared"]
    a0, b1, b2, a3 = [Decimal(row["total_ms"]) for row in rows]
    dense = (a0 + a3) / 2
    r75 = (b1 + b2) / 2
    return {
        "shared_mean_ms": str(dense),
        "r75_mean_ms": str(r75),
        "two_differences_ms": [str(a0 - b1), str(a3 - b2)],
        "mean_difference_ms": str(dense - r75),
        "relative_reduction_pct": round(float(100 * (dense - r75) / dense), 4),
    }


def summary():
    review = load(EVIDENCE / "runs/review.json")
    scores = json.loads(review["responses"][-1])
    arms = {}
    for arm, label in REVIEW_LABELS.items():
        record = load(EVIDENCE / f"runs/{arm}.json")
        assert record["status"] == "completed" and record["usage"]
        assert [item["id"] for item in scores[label]] == list(range(1, 13))
        failures = [item["id"] for item in scores[label] if not item["pass"]]
        reads = record["reads"]
        materials = [name for call in reads if call["success"] for name in call["files"]]
        loaded_rules = sum(call["asset_bytes"][name] for call in reads if call["success"]
                           for name in call["files"] if name in RULE_FILES)
        usage = record["usage"]
        arms[arm] = {
            **{key: record[key] for key in ("task_chars", "task_bytes", "initial_rules_bytes", "prompt_bytes")},
            "rules_read_bytes": loaded_rules,
            "effective_rules_bytes_with_repeated_reads": record["initial_rules_bytes"] + loaded_rules,
            "read_calls": len(reads),
            "successful_asset_reads": len(materials),
            "distinct_assets": len(set(materials)),
            "read_reply_bytes": sum(call["returned_bytes"] for call in reads),
            "guard_events": record["guard_events"],
            "input_tokens": usage["inputTokens"],
            "cached_input_tokens": usage["cachedInputTokens"],
            "input_minus_cached_tokens": usage["inputTokens"] - usage["cachedInputTokens"],
            "output_tokens": usage["outputTokens"],
            "passed": 12 - len(failures),
            "failed_items": failures,
            "critical_failed_items": sorted(CRITICAL.intersection(failures)),
        }
    return {"abba": abba(), "arms": arms, "blind_review_usage": review["usage"]}


def manifest():
    files = {}
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file() or path.name == "MANIFEST.json" or "__pycache__" in path.parts:
            continue
        raw = path.read_bytes()
        files[path.relative_to(ROOT).as_posix()] = {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
    return {"files": files}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="write summary and manifest to the evidence directory")
    args = parser.parse_args()
    data = json.dumps(summary(), ensure_ascii=False, indent=2) + "\n"
    if args.write:
        (EVIDENCE / "summary.json").write_bytes(data.encode("utf-8"))
        packed = json.dumps(manifest(), ensure_ascii=False, indent=2) + "\n"
        (EVIDENCE / "MANIFEST.json").write_bytes(packed.encode("utf-8"))
    print(data, end="")


if __name__ == "__main__":
    main()
