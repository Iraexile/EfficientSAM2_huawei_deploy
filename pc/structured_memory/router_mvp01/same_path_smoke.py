"""One same-path smoke against the archived Phase B masks."""
import json
import os
from pathlib import Path
import sys
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[2]
sys.path.insert(0, str(WORKSPACE))
from pc.structured_memory.v3_practical_u50.src.davis_runtime import run_video

SOURCE = Path(os.environ["ROUTER_ASSET_ROOT"]).resolve()
DAVIS = SOURCE / "pc/outputs/davis2017/DAVIS"
ARCHIVE = SOURCE / "pc/structured_memory/v3_practical_u50/results/phase_b/predictions/val"
sequence = "bike-packing"
rows = []
for config in ("E0", "U50-S64"):
    result = run_video(
        config_id=config, subset="val", sequence=sequence,
        davis_root=DAVIS, prediction_root=HERE / "private/smoke" / config,
        max_frame_num_to_track=8,
    )
    all_equal = True
    for i in range(len(result["frame_names"])):
        name = f"{i:05d}.png"
        current = np.asarray(Image.open(HERE / "private/smoke" / config / sequence / name))
        archived = np.asarray(Image.open(ARCHIVE / config / sequence / name))
        all_equal &= bool(np.array_equal(current, archived))
    rows.append({"config": config, "frames": len(result["frame_names"]), "objects": result["object_ids"],
                 "decoded_masks_equal": all_equal, "selector_events": len(result["events"]),
                 "condition_memory_unmodified": result["condition_memory_unmodified"]})
out = {"sequence": sequence, "checks": rows, "pass": all(r["decoded_masks_equal"] and r["condition_memory_unmodified"] for r in rows)}
(HERE / "same_path_smoke.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
print(json.dumps(out))
if not out["pass"]:
    raise SystemExit("Same path smoke FAIL")
