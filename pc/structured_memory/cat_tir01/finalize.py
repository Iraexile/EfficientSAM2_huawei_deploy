"""Create a public manifest of immutable CAT-TIR-01 files and numeric checks."""
import csv,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def count(path):
    with (ROOT/path).open(encoding="utf-8",newline="") as f:return sum(1 for _ in csv.DictReader(f))
def main():
    assert count("evidence/p0_frames.csv")==14228
    assert count("evidence/continuous_p1_deltas.csv")==264
    assert count("evidence/p1_snapshot_correctness.csv")==72
    assert count("evidence/continuous_correctness.csv")==1056
    assert count("evidence/performance_raw.csv")==1056
    assert count("evidence/performance_layer_raw.csv")==4224
    assert count("evidence/paired_rounds.csv")==24
    files=[]
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file() or "__pycache__" in p.parts or p.name=="EVIDENCE_MANIFEST.json":continue
        b=p.read_bytes()
        files.append({"path":p.relative_to(ROOT).as_posix(),"bytes":len(b),"sha256":hashlib.sha256(b).hexdigest()})
    manifest={"schema":"cat-tir01-ordinary-evidence/v1","issue":20,
        "research_scope":"P0 offline, 72 isolated P1, six-video F7-F17 continuous P1 CPU Replay; not full B2 or device",
        "source_refs":{"P1":"f90cda717d4eafdda9bf111e836a4f9cdbd51a59",
          "B2_context_only":"857f330d357904c57cf3583038458d156295e51d",
          "CAT00":"ef3b0755dd73475fe58a8f9646f7cbaa2aaedf7a",
          "CAT00V":"f1f5cd671b6a3a44475012f8526a0fc4a2d3bc3e",
          "CAT02AR_parent":"b2665580e7fbaf2daa53004fd75cf44d54e7be26",
          "KVR01_replay_source_sha256":"f9422fc011e17447bc02fb03b6115ed5a7d0fee4eafad56f657300d9f525a4d5"},
        "counts":{"p0_events":14228,"continuous_p1_events":264,"isolated_p1_cases":72,
          "continuous_numerical_rows":1056,"timed_frames":1056,"timed_layers":4224,"paired_video_rounds":24},
        "files":files,"private_inputs_published":False,"formal_gacp_state_changed":False}
    (ROOT/"EVIDENCE_MANIFEST.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"files":len(files),"report_sha256":next(f["sha256"] for f in files if f["path"]=="CAT_TIR01_REPORT.md")}))
if __name__=="__main__":main()
