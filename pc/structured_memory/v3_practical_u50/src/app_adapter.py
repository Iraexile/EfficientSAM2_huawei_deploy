"""Apply/remove the signed-app adapter for MVP05, preserving dirty entry bytes."""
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
    "page_ets": ENTRY / "src/main/ets/pages/Mvp05Cpu.ets",
    "ability_ets": ENTRY / "src/main/ets/gpuprobe/Mvp05CpuAbility.ets",
}
MARK = "V3_MVP05_CPU_20261205"
BACKUPS = ROOT / "artifacts/app_adapter_backup"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def apply():
    BACKUPS.mkdir(parents=True, exist_ok=True)
    state = {}
    for key, path in TARGETS.items():
        backup = BACKUPS / key
        existed = path.exists()
        state[key] = {"path": str(path.relative_to(WORKSPACE)), "existed": existed,
                      "backup_sha256": digest(path) if existed else None}
        if existed and not backup.exists():
            shutil.copy2(path, backup)
    cmake = TARGETS["cmake"].read_text(encoding="utf-8")
    if MARK not in cmake:
        addition = f'''\n# {MARK}_BEGIN\nadd_library(mvp05_cpu_probe SHARED "${{SAM2_ROOT}}/pc/structured_memory/v3_practical_u50/native/mvp05_cpu_bridge.cpp")\ntarget_include_directories(mvp05_cpu_probe PRIVATE "${{SAM2_ROOT}}/pc/structured_memory/v3_practical_u50/native")\ntarget_link_libraries(mvp05_cpu_probe PRIVATE libace_napi.z.so libmindspore_lite_ndk.so)\n# {MARK}_END\n'''
        TARGETS["cmake"].write_text(cmake + addition, encoding="utf-8")
    module = TARGETS["module"].read_text(encoding="utf-8")
    if "Mvp05CpuAbility" not in module:
        needle = '    ],\n    "requestPermissions"'
        addition = '''      ,{"name":"Mvp05CpuAbility","srcEntry":"./ets/gpuprobe/Mvp05CpuAbility.ets","metadata":[{"name":"ohos.networksecurity.config","resource":"$profile:network_config"}],"startWindowIcon":"$media:startIcon","startWindowBackground":"$color:start_window_background","exported":true}\n'''
        if needle not in module:
            raise RuntimeError("module.json5 insertion point not found")
        TARGETS["module"].write_text(module.replace(needle, addition + needle, 1), encoding="utf-8")
    pages = json.loads(TARGETS["pages"].read_text(encoding="utf-8"))
    if "pages/Mvp05Cpu" not in pages["src"]:
        pages["src"].append("pages/Mvp05Cpu")
        TARGETS["pages"].write_text(json.dumps(pages, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    shutil.copy2(ROOT / "native/Mvp05Cpu.ets", TARGETS["page_ets"])
    shutil.copy2(ROOT / "native/Mvp05CpuAbility.ets", TARGETS["ability_ets"])
    (BACKUPS / "state.json").write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    print("MVP05 CPU app adapter applied; original entry bytes backed up.")


def restore():
    state_path = BACKUPS / "state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    for key, path in TARGETS.items():
        record = state[key]
        backup = BACKUPS / key
        if record["existed"]:
            if not backup.is_file() or digest(backup) != record["backup_sha256"]:
                raise RuntimeError(f"Backup identity mismatch: {key}")
            shutil.copy2(backup, path)
            if digest(path) != record["backup_sha256"]:
                raise RuntimeError(f"Restore identity mismatch: {key}")
        elif path.exists():
            path.unlink()
    print("MVP05 CPU app adapter removed; original entry bytes restored and verified.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--restore", action="store_true")
    args = parser.parse_args()
    restore() if args.restore else apply()
