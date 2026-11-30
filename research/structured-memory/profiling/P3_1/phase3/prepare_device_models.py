"""Prepare isolated smoke inputs; never alter frozen Replay or Reference files."""
from pathlib import Path
import hashlib
import json
import shutil

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[3]
SOURCE = WORKSPACE / "pc" / "structured_memory" / "gpu_fine_profile" / "dynamic_models"
DEST = HERE / "device_models"
CASES = ("dynamic_topk_f007_l0", "dynamic_mtp_f007_l1")
RUN = "phase3_smoke_20261127"


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    jobs = []
    provenance = []
    for case in CASES:
        for mode in ("baseline", "flash"):
            name = f"{case}_{mode}"
            src = SOURCE / case
            dst = DEST / name
            dst.mkdir(parents=True, exist_ok=True)
            for filename in ("model.bin", "inputs.txt", "shapes.txt", "input_0.bin", "input_1.bin", "input_2.bin", "ref_0.bin"):
                shutil.copy2(src / filename, dst / filename)
            shutil.copy2(HERE / "references" / case / "reference_a_wb.bin", dst / "reference_a_wb.bin")
            shutil.copy2(HERE / "references" / case / "reference_b_sdpa.bin", dst / "reference_b_sdpa.bin")
            lines = (src / "model.param").read_text(encoding="utf-8").splitlines()
            output = []
            for line in lines:
                if line.startswith("SDPA "):
                    line += " 6=0.0625 19=" + ("1" if mode == "flash" else "0")
                output.append(line)
            (dst / "model.param").write_text("\n".join(output) + "\n", encoding="utf-8")
            (dst / "refs.txt").write_text(
                "3 1048576 reference_a_wb.bin reference_b_sdpa.bin\n"
                "out0 1048576 ref_0.bin ref_0.bin\n", encoding="utf-8")
            files = ["model.param", "model.bin", "inputs.txt", "shapes.txt", "refs.txt",
                     "input_0.bin", "input_1.bin", "input_2.bin", "ref_0.bin",
                     "reference_a_wb.bin", "reference_b_sdpa.bin"]
            (dst / "files.json").write_text(json.dumps(files, indent=2), encoding="utf-8")
            (dst / "input_hashes.json").write_text(json.dumps({name: sha256(dst / name) for name in files}, indent=2), encoding="utf-8")
            provenance.append({"job": name, "case": case, "mode": mode, "source": str(src),
                               "source_param_sha256": sha256(src / "model.param"),
                               "isolated_param_sha256": sha256(dst / "model.param")})
            jobs.append(name)
    # Establish both baselines before attempting either new Flash pipeline.
    ordered = [f"{case}_{mode}" for mode in ("baseline", "flash") for case in CASES]
    (HERE / "device_run.json").write_text(json.dumps({"run": RUN, "graphs": ordered}, indent=2), encoding="utf-8")
    (HERE / "device_model_provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(json.dumps({"run": RUN, "jobs": ordered, "root": str(DEST)}, indent=2))


if __name__ == "__main__":
    main()
