#!/usr/bin/env python3
"""Apply or restore the isolated MVP-03-A.1 signed-app capture adapter."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parents[2]
ENTRY = WORKSPACE / "entry"
BACKUP = ROOT / ".build/app_adapter_backup"
TARGETS = {
    "cmake": ENTRY / "src/main/cpp/CMakeLists.txt",
    "module": ENTRY / "src/main/module.json5",
    "pages": ENTRY / "src/main/resources/base/profile/main_pages.json",
    "page": ENTRY / "src/main/ets/pages/Mvp03A1Capture.ets",
    "ability": ENTRY / "src/main/ets/gpuprobe/Mvp03A1CaptureAbility.ets",
}
MARK = "PHASE_D_MVP03_A1_CAPTURE_20261207"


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
set(MVP03_A1_DIR "${{SAM2_ROOT}}/pc/structured_memory/phase_d_mvp03_a1_capture/native")
add_library(mvp03_a1_capture_probe SHARED
    "${{MVP03_A1_DIR}}/mvp03_a1_capture_bridge.cpp"
    "${{MVP03_A1_DIR}}/phase_c_video_capture.cpp")
target_include_directories(mvp03_a1_capture_probe PRIVATE "${{SAM2_ROOT}}/entry/src/main/cpp")
target_link_libraries(mvp03_a1_capture_probe PRIVATE libace_napi.z.so libmindspore_lite_ndk.so libhilog_ndk.z.so)
# {MARK}_END
'''
        TARGETS["cmake"].write_text(cmake + addition, encoding="utf-8")
    module = TARGETS["module"].read_text(encoding="utf-8")
    if "Mvp03A1CaptureAbility" not in module:
        needle = '    ],\n    "requestPermissions"'
        addition = '      ,{"name":"Mvp03A1CaptureAbility","srcEntry":"./ets/gpuprobe/Mvp03A1CaptureAbility.ets","metadata":[{"name":"ohos.networksecurity.config","resource":"$profile:network_config"}],"startWindowIcon":"$media:startIcon","startWindowBackground":"$color:start_window_background","exported":true}\n'
        if needle not in module:
            raise RuntimeError("module insertion point not found")
        TARGETS["module"].write_text(module.replace(needle, addition + needle, 1), encoding="utf-8")
    pages = json.loads(TARGETS["pages"].read_text(encoding="utf-8"))
    if "pages/Mvp03A1Capture" not in pages["src"]:
        pages["src"].append("pages/Mvp03A1Capture")
        TARGETS["pages"].write_text(json.dumps(pages, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    shutil.copy2(ROOT / "native/Mvp03A1Capture.ets", TARGETS["page"])
    shutil.copy2(ROOT / "native/Mvp03A1CaptureAbility.ets", TARGETS["ability"])
    (BACKUP / "state.json").write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    print("MVP03_A1 app adapter applied")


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
    print("MVP03_A1 app adapter restored and verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--restore", action="store_true")
    args = parser.parse_args()
    restore() if args.restore else apply()
