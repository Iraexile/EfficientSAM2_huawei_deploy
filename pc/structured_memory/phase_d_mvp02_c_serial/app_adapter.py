#!/usr/bin/env python3
"""Apply or restore the isolated signed-app adapter; never touches production inference."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
WORKTREE = ROOT.parents[2]
ENTRY = WORKTREE / "entry"
BACKUP = ROOT / ".build/app_adapter_backup"
TARGETS = {
    "cmake": ENTRY / "src/main/cpp/CMakeLists.txt",
    "module": ENTRY / "src/main/module.json5",
    "pages": ENTRY / "src/main/resources/base/profile/main_pages.json",
    "index": ENTRY / "src/main/ets/pages/Index.ets",
    "page": ENTRY / "src/main/ets/pages/Mvp02CSerial.ets",
    "ability": ENTRY / "src/main/ets/gpuprobe/Mvp02CSerialAbility.ets",
}
MARK = "PHASE_D_MVP02_C_SERIAL_20261207"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def apply() -> None:
    BACKUP.mkdir(parents=True, exist_ok=True)
    state_path = BACKUP / "state.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
    for key, path in TARGETS.items():
        if key in state:
            continue
        existed = path.exists()
        backup = BACKUP / key
        state[key] = {"existed": existed, "sha256": digest(path) if existed else None}
        if existed and not backup.exists():
            shutil.copy2(path, backup)
    cmake = TARGETS["cmake"].read_text(encoding="utf-8")
    if MARK not in cmake:
        addition = f'''
# {MARK}_BEGIN
set(MVP02C_DIR "${{SAM2_ROOT}}/pc/structured_memory/phase_d_mvp02_c_serial")
add_library(mvp02c_serial_probe SHARED
    "${{MVP02C_DIR}}/native/mvp02c_serial_bridge.cpp"
    "${{SAM2_ROOT}}/pc/structured_memory/v3_practical_u50/mvp02_a_cpp/block_memory.cpp"
    "${{SAM2_ROOT}}/pc/structured_memory/phase_d_mvp02_b_smr_runner/benchmark_runner.cpp"
    "${{SAM2_ROOT}}/pc/structured_memory/phase_d_mvp02_b_smr_runner/smr_variants.cpp"
    "${{SAM2_ROOT}}/pc/structured_memory/phase_d_mvp01_b_selection_table/selection_table.cpp")
target_include_directories(mvp02c_serial_probe PRIVATE "${{MVP02C_DIR}}")
target_compile_features(mvp02c_serial_probe PRIVATE cxx_std_17)
target_compile_options(mvp02c_serial_probe PRIVATE -O2 -ffp-contract=off -Wall -Wextra -pedantic)
target_link_libraries(mvp02c_serial_probe PRIVATE libace_napi.z.so)
# {MARK}_END
'''
        TARGETS["cmake"].write_text(cmake + addition, encoding="utf-8")
    module = TARGETS["module"].read_text(encoding="utf-8")
    if "Mvp02CSerialAbility" not in module:
        needle = '    ],\n    "requestPermissions"'
        addition = '''      ,{"name":"Mvp02CSerialAbility","srcEntry":"./ets/gpuprobe/Mvp02CSerialAbility.ets","metadata":[{"name":"ohos.networksecurity.config","resource":"$profile:network_config"}],"startWindowIcon":"$media:startIcon","startWindowBackground":"$color:start_window_background","exported":true}\n'''
        if needle not in module:
            raise RuntimeError("module insertion point not found")
        TARGETS["module"].write_text(module.replace(needle, addition + needle, 1), encoding="utf-8")
    pages = json.loads(TARGETS["pages"].read_text(encoding="utf-8"))
    if "pages/Mvp02CSerial" not in pages["src"]:
        pages["src"].append("pages/Mvp02CSerial")
        TARGETS["pages"].write_text(json.dumps(pages, indent=2) + "\n", encoding="utf-8")
    shutil.copy2(ROOT / "native/Index.ets", TARGETS["index"])
    shutil.copy2(ROOT / "native/Mvp02CSerial.ets", TARGETS["page"])
    shutil.copy2(ROOT / "native/Mvp02CSerialAbility.ets", TARGETS["ability"])
    (BACKUP / "state.json").write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    print("MVP02C app adapter applied")


def restore() -> None:
    state = json.loads((BACKUP / "state.json").read_text(encoding="utf-8"))
    for key, path in TARGETS.items():
        record = state[key]
        backup = BACKUP / key
        if record["existed"]:
            if not backup.is_file() or digest(backup) != record["sha256"]:
                raise RuntimeError(f"adapter backup mismatch: {key}")
            shutil.copy2(backup, path)
            if digest(path) != record["sha256"]:
                raise RuntimeError(f"adapter restore mismatch: {key}")
        elif path.exists():
            path.unlink()
    print("MVP02C app adapter restored and verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--restore", action="store_true")
    args = parser.parse_args()
    restore() if args.restore else apply()
