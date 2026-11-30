#!/usr/bin/env python3
"""Repair legacy hand-written CSV delimiter issues, then emit standard CSV.

The transformation is limited to the two reviewed audit tables. All fields are
written with csv.writer; embedded ASCII commas are preserved as field content.
"""
from pathlib import Path
import csv

OUT = Path(__file__).resolve().parent


def read_rows(name):
    with (OUT / name).open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.reader(stream))


def write_rows(name, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream, quoting=csv.QUOTE_MINIMAL, lineterminator="\n")
        writer.writerows(rows)


def repair_model_semantics():
    rows = read_rows("model_semantics.csv")
    assert len(rows[0]) == 7
    repaired = 0
    output = [rows[0]]
    for row in rows[1:]:
        # Legacy overflow occurred only in the final evidence field because
        # source line lists contained unquoted ASCII commas.
        if len(row) > 7:
            row = row[:6] + [",".join(row[6:])]
            repaired += 1
        assert len(row) == 7, (row[0], len(row))
        output.append(row)
    write_rows("model_semantics.csv", output)
    return repaired


def repair_controlled_precheck():
    rows = read_rows("controlled_comparison_precheck.csv")
    assert len(rows[0]) == 5
    repaired = 0
    output = [rows[0]]
    for row in rows[1:]:
        # The legacy output-shape field [1,256,64,64] was split into four
        # fields. Merge the variable middle back into the required condition.
        if len(row) > 5:
            assert row[0] == "Token 顺序与输出 Layout"
            row = [row[0], ",".join(row[1:-3])] + row[-3:]
            repaired += 1
        assert len(row) == 5, (row[0], len(row))
        output.append(row)
    write_rows("controlled_comparison_precheck.csv", output)
    return repaired


if __name__ == "__main__":
    print(f"model_semantics repaired rows: {repair_model_semantics()}")
    print(f"controlled_comparison_precheck repaired rows: {repair_controlled_precheck()}")
