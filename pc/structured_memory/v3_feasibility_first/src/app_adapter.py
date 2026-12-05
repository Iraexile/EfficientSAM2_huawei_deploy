"""Apply/remove the minimal signed-app adapter for Track B CPU measurements.

Only generated adapter edits are touched; pre-existing workspace modifications
are preserved byte-for-byte. The canonical sources remain in this directory.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WORKSPACE = ROOT.parents[2]
ENTRY = WORKSPACE / "entry"
TARGETS = {
    "cmake": ENTRY / "src/main/cpp/CMakeLists.txt",
    "module": ENTRY / "src/main/module.json5",
    "pages": ENTRY / "src/main/resources/base/profile/main_pages.json",
}
MARK = "V3_TRACK_B_CPU_20261205"


def apply():
    backups = ROOT / "artifacts/app_adapter_backup"
    backups.mkdir(parents=True, exist_ok=True)
    state = {}
    for key, path in TARGETS.items():
        backup = backups / key
        if not backup.exists():
            shutil.copy2(path, backup)
        state[key] = {"path": str(path.relative_to(WORKSPACE)), "backup_sha256": hashlib.sha256(backup.read_bytes()).hexdigest()}
    cmake = TARGETS["cmake"].read_text(encoding="utf-8")
    if MARK not in cmake:
        addition = f'''\n# {MARK}_BEGIN\nadd_library(track_b_cpu_probe SHARED "${{SAM2_ROOT}}/pc/structured_memory/v3_feasibility_first/native/track_b_cpu_bridge.cpp")\ntarget_include_directories(track_b_cpu_probe PRIVATE "${{SAM2_ROOT}}/pc/structured_memory/v3_feasibility_first/native")\ntarget_link_libraries(track_b_cpu_probe PRIVATE libace_napi.z.so libmindspore_lite_ndk.so)\n# {MARK}_END\n'''
        TARGETS["cmake"].write_text(cmake + addition, encoding="utf-8")
    module = TARGETS["module"].read_text(encoding="utf-8")
    if "TrackBCpuAbility" not in module:
        needle = '    ],\n    "requestPermissions"'
        addition = '''      ,{"name":"TrackBCpuAbility","srcEntry":"./ets/gpuprobe/TrackBCpuAbility.ets","metadata":[{"name":"ohos.networksecurity.config","resource":"$profile:network_config"}],"startWindowIcon":"$media:startIcon","startWindowBackground":"$color:start_window_background","exported":true}\n'''
        if needle not in module:
            raise RuntimeError("module.json5 insertion point not found")
        TARGETS["module"].write_text(module.replace(needle, addition + needle, 1), encoding="utf-8")
    pages = json.loads(TARGETS["pages"].read_text(encoding="utf-8"))
    if "pages/TrackBCpu" not in pages["src"]:
        pages["src"].append("pages/TrackBCpu")
        TARGETS["pages"].write_text(json.dumps(pages, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    shutil.copy2(ROOT / "native/TrackBCpu.ets", ENTRY / "src/main/ets/pages/TrackBCpu.ets")
    shutil.copy2(ROOT / "native/TrackBCpuAbility.ets", ENTRY / "src/main/ets/gpuprobe/TrackBCpuAbility.ets")
    (backups / "state.json").write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    print("Track B CPU app adapter applied; pre-existing files backed up.")


def restore():
    backups = ROOT / "artifacts/app_adapter_backup"
    for key, path in TARGETS.items():
        backup = backups / key
        if backup.is_file():
            shutil.copy2(backup, path)
    for path in [ENTRY / "src/main/ets/pages/TrackBCpu.ets", ENTRY / "src/main/ets/gpuprobe/TrackBCpuAbility.ets"]:
        if path.is_file():
            path.unlink()
    print("Track B CPU app adapter removed; original bytes restored.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--restore", action="store_true")
    args = parser.parse_args()
    restore() if args.restore else apply()
