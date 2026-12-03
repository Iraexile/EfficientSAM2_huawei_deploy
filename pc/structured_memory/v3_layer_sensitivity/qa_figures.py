"""Run mandatory rendered PDF QA for B01-B10 and C01-C03 figures."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
QA = FIG / "qa"
SCRIPTS = os.environ.get("NATURE_FIGURE_SCRIPTS")
if not SCRIPTS:
    raise SystemExit("Set NATURE_FIGURE_SCRIPTS to the nature-figure scripts directory")


def main() -> None:
    prefix = sys.argv[1] if len(sys.argv) > 1 else "B"
    pdfs = sorted(FIG.glob(f"{prefix}[0-9][0-9]_*.pdf"))
    if not pdfs:
        raise SystemExit(f"No final PDFs matched {prefix}")
    records = []
    for pdf in pdfs:
        text = subprocess.run(
            [sys.executable, str(Path(SCRIPTS) / "audit_pdf_text.py"), str(pdf), "--min-pt", "5", "--json"],
            text=True, capture_output=True, encoding="utf-8", errors="replace",
        )
        collision_json = QA / f"{pdf.stem}.collision-audit.json"
        collision = subprocess.run(
            [sys.executable, str(Path(SCRIPTS) / "audit_figure_collisions.py"), str(pdf),
             "--json-out", str(collision_json), "--overlay-pdf", str(QA / f"{pdf.stem}.collision-audit.pdf")],
            text=True, capture_output=True, encoding="utf-8", errors="replace",
        )
        collision_data = json.loads(collision_json.read_text(encoding="utf-8")) if collision_json.exists() else {}
        record = {
            "figure": pdf.name, "text_returncode": text.returncode,
            "text_output": text.stdout.strip(), "text_stderr": text.stderr.strip(),
            "collision_returncode": collision.returncode,
            "collision_verdict": collision_data.get("verdict"),
            "collision_summary": collision_data.get("summary"),
            "collision_stdout": collision.stdout.strip(), "collision_stderr": collision.stderr.strip(),
        }
        records.append(record)
        print(pdf.stem, "text", text.returncode, "collision", collision.returncode, record["collision_verdict"], flush=True)
    summary = {
        "figures": records,
        "all_pass": all(r["text_returncode"] == 0 and r["collision_returncode"] == 0 for r in records),
        "note": "Automated QA complements, but does not replace, final-size visual inspection.",
    }
    (QA / f"{prefix}_qa_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if not summary["all_pass"]:
        raise SystemExit("Rendered figure QA failed; inspect the preserved JSON reports")


if __name__ == "__main__":
    main()
