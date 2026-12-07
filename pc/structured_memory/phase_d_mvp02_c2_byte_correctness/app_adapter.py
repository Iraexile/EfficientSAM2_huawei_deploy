#!/usr/bin/env python3
"""Apply or restore the isolated C.2 correctness-only signed-app adapter."""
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
    "page": ENTRY / "src/main/ets/pages/Mvp02C2Correctness.ets",
    "ability": ENTRY / "src/main/ets/gpuprobe/Mvp02C2CorrectnessAbility.ets",
}
MARK = "PHASE_D_MVP02_C2_BYTE_CORRECTNESS_20261207"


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
set(MVP02C2_DIR "${{SAM2_ROOT}}/pc/structured_memory/phase_d_mvp02_c2_byte_correctness")
add_library(mvp02c2_correctness_probe SHARED
    "${{MVP02C2_DIR}}/native/mvp02c2_correctness_bridge.cpp"
    "${{SAM2_ROOT}}/pc/structured_memory/v3_practical_u50/mvp02_a_cpp/block_memory.cpp")
target_include_directories(mvp02c2_correctness_probe PRIVATE "${{MVP02C2_DIR}}")
target_compile_features(mvp02c2_correctness_probe PRIVATE cxx_std_17)
target_compile_options(mvp02c2_correctness_probe PRIVATE -O2 -ffp-contract=off -Wall -Wextra -pedantic)
target_link_libraries(mvp02c2_correctness_probe PRIVATE libace_napi.z.so)
# {MARK}_END
'''
        TARGETS["cmake"].write_text(cmake + addition, encoding="utf-8")
    module = TARGETS["module"].read_text(encoding="utf-8")
    if "Mvp02C2CorrectnessAbility" not in module:
        needle = '    ],\n    "requestPermissions"'
        addition = '''      ,{"name":"Mvp02C2CorrectnessAbility","srcEntry":"./ets/gpuprobe/Mvp02C2CorrectnessAbility.ets","metadata":[{"name":"ohos.networksecurity.config","resource":"$profile:network_config"}],"startWindowIcon":"$media:startIcon","startWindowBackground":"$color:start_window_background","exported":true}\n'''
        if needle not in module:
            raise RuntimeError("module insertion point not found")
        TARGETS["module"].write_text(module.replace(needle, addition + needle, 1), encoding="utf-8")
    pages = json.loads(TARGETS["pages"].read_text(encoding="utf-8"))
    if "pages/Mvp02C2Correctness" not in pages["src"]:
        pages["src"].append("pages/Mvp02C2Correctness")
        TARGETS["pages"].write_text(json.dumps(pages, indent=2) + "\n", encoding="utf-8")
    shutil.copy2(ROOT / "native/Index.ets", TARGETS["index"])
    shutil.copy2(ROOT / "native/Mvp02C2Correctness.ets", TARGETS["page"])
    shutil.copy2(ROOT / "native/Mvp02C2CorrectnessAbility.ets", TARGETS["ability"])
    (BACKUP / "state.json").write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    print("MVP02C2 app adapter applied")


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
    print("MVP02C2 app adapter restored and verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--restore", action="store_true")
    args = parser.parse_args()
    restore() if args.restore else apply()
