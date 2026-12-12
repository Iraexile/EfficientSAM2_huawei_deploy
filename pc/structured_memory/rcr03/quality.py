"""Reuse RCR-02 and extend the fixed quality set by three videos."""
import hashlib
from pathlib import Path
from statistics import mean
import sys

HERE = Path(__file__).resolve().parent
HISTORICAL = HERE.parent / "rcr02"
OLD = "7ec040c59785d986908e8a875473b65256e7f497"
NEW_MOVIES = ("bike-packing", "kite-surf", "goat")
NEW_FRAMES = (69, 50, 90)

sys.path.insert(0, str(HISTORICAL))
import run as runner
import summarize as scores


def controls(root, private):
    result = [scores.control(root, private, movie) for movie in NEW_MOVIES]
    scores.emit(root / "controls.json", result)
    print([(row["movie"], row["passed"]) for row in result])
    return result


def aggregate(root):
    old = HISTORICAL / "evidence"
    assert runner.sha(HISTORICAL / "RCR02_REPORT.md") == "4ece437ece8831380c96a0eb4080f322913f7dcb72befdbef69f31dcfdc08f4e"
    assert runner.sha(old / "MANIFEST.json") == "5c47e3cd41219ceb5f685cacca48e7c6ba9074252948489f11763152595f4644"
    manifest = scores.load(old / "MANIFEST.json")
    used = {"evidence/inputs.json", "evidence/stage-B.json", "evidence/controls.json", "run.py", "summarize.py"}
    for mode in ("p1", "q75"):
        for movie in runner.MOVIES:
            for filename in ("frames.csv", "self_shapes.csv", "selection.jsonl.gz", "run.json"):
                used.add(f"evidence/{mode}/{movie}/{filename}")
    for path in used:
        raw = (HISTORICAL / path).read_bytes()
        assert len(raw) == manifest[path]["bytes"] and hashlib.sha256(raw).hexdigest() == manifest[path]["sha256"]

    a, b = (scores.load(path / "inputs.json") for path in (old, root))
    checked = sorted((set(a) | set(b)) - {"dataset"})
    changed = [key for key in checked if a.get(key) != b.get(key)]
    old_dispatch = scores.load(old / "q75/dog/run.json")["dispatch"]
    if any(scores.load(root / mode / movie / "run.json")["dispatch"] != old_dispatch
           for mode in ("p1", "q100", "q75") for movie in NEW_MOVIES):
        changed.append("sdpa_dispatch")

    current = [scores.summarize(root, root, "q75", movie) for movie in NEW_MOVIES]
    scores.emit(root / "new-quality.json", current)
    previous = scores.load(old / "stage-B.json")["videos"]
    fields = ("movie", "official", "baseline_official", "active", "passed", "pass_jf", "pass_stability",
              "first_mask_difference", "first_frame_drop_gt_1pp", "worst_frame", "worst_frame_drop_pp",
              "empty_with_gt", "new_empty", "new_empty_streak", "severe_drop_streak",
              "selection_summary", "selection_calls")
    rows = [{**{key: item[key] for key in fields}, "evidence_commit": commit}
            for block, commit in ((previous, OLD), (current, None)) for item in block]
    fair = all(row["passed"] for path in (old, root) for row in scores.load(path / "controls.json"))
    decision = "PARTIAL" if changed or not fair else ("B" if all(v["passed"] for v in rows) else "STOP")
    deltas = [row["official"]["delta_pp"] for row in rows]
    scores.emit(root / "six-video.json",
                dict(decision=decision, matched_input_fields=checked, mismatches=changed,
                     controls_passed=fair, old_evidence_commit=OLD, videos=rows,
                     reused_files={key:manifest[key] for key in sorted(used)},
                     mean_delta_pp=None if decision=="PARTIAL" else mean(deltas),
                     worst_delta_pp=None if decision=="PARTIAL" else min(deltas)))
    print(f"QUALITY {decision} {deltas}")


if __name__ == "__main__":
    if sys.argv[1] == "aggregate":
        aggregate(Path(sys.argv[2]))
    elif sys.argv[1] == "controls":
        result = controls(Path(sys.argv[2]), Path(sys.argv[3]))
        sys.exit(0 if all(row["passed"] for row in result) else 3)
    else:
        runner.MOVIES, runner.FRAMES = NEW_MOVIES, NEW_FRAMES
        runner.main()
