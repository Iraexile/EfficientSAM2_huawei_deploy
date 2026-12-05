"""Apply/remove only the Phase C video app additions with byte-identity backups."""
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
BACKUPS = ROOT / "artifacts/phase_c_video_app_adapter_backup"
TARGETS = {
    "video_page": ENTRY / "src/main/ets/pages/Mvp05PhaseC.ets",
    "video_ability": ENTRY / "src/main/ets/gpuprobe/Mvp05PhaseCAbility.ets",
}


def digest(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def apply():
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
        state[key] = {"path": str(path.relative_to(WORKSPACE)), "existed": existed,
                      "backup_sha256": digest(path) if existed else None}
        if existed and not backup.exists():
            shutil.copy2(path, backup)
    cmake = paths["cmake"].read_text(encoding="utf-8")
    if "phase_c_video_probe" not in cmake:
        addition = '''
# V3_MVP05_PHASE_C_VIDEO_BEGIN
add_library(phase_c_video_probe SHARED
    "${SAM2_ROOT}/pc/structured_memory/v3_practical_u50/native/phase_c_video_bridge.cpp"
    "${SAM2_ROOT}/pc/structured_memory/v3_practical_u50/native/phase_c_video.cpp")
target_include_directories(phase_c_video_probe PRIVATE "${SAM2_ROOT}/entry/src/main/cpp")
target_link_libraries(phase_c_video_probe PRIVATE libace_napi.z.so libmindspore_lite_ndk.so libhilog_ndk.z.so)
# V3_MVP05_PHASE_C_VIDEO_END
'''
        paths["cmake"].write_text(cmake + addition, encoding="utf-8")
    module = paths["module"].read_text(encoding="utf-8")
    if "Mvp05PhaseCAbility" not in module:
        needle = '    ],\n    "requestPermissions"'
        addition = '      ,{"name":"Mvp05PhaseCAbility","srcEntry":"./ets/gpuprobe/Mvp05PhaseCAbility.ets","metadata":[{"name":"ohos.networksecurity.config","resource":"$profile:network_config"}],"startWindowIcon":"$media:startIcon","startWindowBackground":"$color:start_window_background","exported":true}\n'
        if needle not in module:
            raise RuntimeError("module insertion point not found")
        paths["module"].write_text(module.replace(needle, addition + needle, 1), encoding="utf-8")
    pages = json.loads(paths["pages"].read_text(encoding="utf-8"))
    if "pages/Mvp05PhaseC" not in pages["src"]:
        pages["src"].append("pages/Mvp05PhaseC")
        paths["pages"].write_text(json.dumps(pages, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    shutil.copy2(ROOT / "native/Mvp05PhaseC.ets", TARGETS["video_page"])
    shutil.copy2(ROOT / "native/Mvp05PhaseCAbility.ets", TARGETS["video_ability"])
    (BACKUPS / "state.json").write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    print("Phase C video app adapter applied")


def restore():
    state = json.loads((BACKUPS / "state.json").read_text(encoding="utf-8"))
    for key, record in state.items():
        path = WORKSPACE / record["path"]
        backup = BACKUPS / key
        if record["existed"]:
            if not backup.is_file() or digest(backup) != record["backup_sha256"]:
                raise RuntimeError(f"backup identity mismatch {key}")
            shutil.copy2(backup, path)
            if digest(path) != record["backup_sha256"]:
                raise RuntimeError(f"restore identity mismatch {key}")
        elif path.exists():
            path.unlink()
    print("Phase C video app adapter restored")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--restore", action="store_true")
    args = parser.parse_args()
    restore() if args.restore else apply()
