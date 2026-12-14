"""Apply or restore only the independent KVR-02 application additions.

The build runs in the main HarmonyOS application workspace (which holds the
signing configuration); the RCR-04 sources stay in this isolated worktree and are
referenced by absolute path from the injected CMake target. Backups use SHA-256
identity checks and restore removes only the files this adapter created.
"""
from __future__ import annotations

import argparse
import os
import hashlib
import json
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
ROOT = HERE
APP_WORKSPACE = Path(os.environ["RCR04_APP_WORKSPACE"])
ENTRY = APP_WORKSPACE / "entry"
BACKUPS = Path(os.environ["RCR08_PRIVATE"]) / "app_adapter_backup"
TARGETS = {
    "page": ENTRY / "src/main/ets/pages/Kvr02.ets",
    "ability": ENTRY / "src/main/ets/gpuprobe/Kvr02Ability.ets",
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def apply() -> None:
    BACKUPS.mkdir(parents=True, exist_ok=True)
    paths = {
        "cmake": ENTRY / "src/main/cpp/CMakeLists.txt",
        "module": ENTRY / "src/main/module.json5",
        "pages": ENTRY / "src/main/resources/base/profile/main_pages.json",
        **TARGETS,
    }
    state = {}
    for key, path in paths.items():
        backup = BACKUPS / key
        existed = path.exists()
        state[key] = {"path": str(path.relative_to(APP_WORKSPACE)), "existed": existed,
                      "backup_sha256": digest(path) if existed else None}
        if existed and not backup.exists():
            shutil.copy2(path, backup)
    native = str(ROOT / "native").replace("\\", "/")
    cmake = paths["cmake"].read_text(encoding="utf-8")
    if "kvr02_probe" not in cmake:
        addition = f'''
# KVR02_BEGIN
add_library(kvr02_probe SHARED
    "{native}/kvr02_bridge.cpp"
    "{native}/kvr02_video.cpp")
target_include_directories(kvr02_probe PRIVATE "{native}")
target_include_directories(kvr02_probe PRIVATE "${{SAM2_ROOT}}/entry/src/main/cpp")
target_link_libraries(kvr02_probe PRIVATE libace_napi.z.so libmindspore_lite_ndk.so libhilog_ndk.z.so)
# KVR02_END
'''
        paths["cmake"].write_text(cmake + addition, encoding="utf-8")
    module = paths["module"].read_text(encoding="utf-8")
    if "Kvr02Ability" not in module:
        needle = '    ],\n    "requestPermissions"'
        addition = '      ,{"name":"Kvr02Ability","srcEntry":"./ets/gpuprobe/Kvr02Ability.ets","metadata":[{"name":"ohos.networksecurity.config","resource":"$profile:network_config"}],"startWindowIcon":"$media:startIcon","startWindowBackground":"$color:start_window_background","exported":true}\n'
        if needle not in module:
            raise RuntimeError("module insertion point not found")
        paths["module"].write_text(module.replace(needle, addition + needle, 1), encoding="utf-8")
    pages = json.loads(paths["pages"].read_text(encoding="utf-8"))
    if "pages/Kvr02" not in pages["src"]:
        pages["src"].append("pages/Kvr02")
        paths["pages"].write_text(json.dumps(pages, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    shutil.copy2(ROOT / "native/Kvr02.ets", TARGETS["page"])
    shutil.copy2(ROOT / "native/Kvr02Ability.ets", TARGETS["ability"])
    (BACKUPS / "state.json").write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    print("KVR-02 app adapter applied")


def restore() -> None:
    state = json.loads((BACKUPS / "state.json").read_text(encoding="utf-8"))
    for key, record in state.items():
        path = APP_WORKSPACE / record["path"]
        backup = BACKUPS / key
        if record["existed"]:
            if not backup.is_file() or digest(backup) != record["backup_sha256"]:
                raise RuntimeError(f"backup identity mismatch {key}")
            shutil.copy2(backup, path)
            if digest(path) != record["backup_sha256"]:
                raise RuntimeError(f"restore identity mismatch {key}")
        elif path.exists():
            path.unlink()
    print("KVR-02 app adapter restored")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--restore", action="store_true")
    args = parser.parse_args()
    restore() if args.restore else apply()
