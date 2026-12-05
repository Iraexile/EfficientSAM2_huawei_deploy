"""Apply/remove only the signed B.1 app additions with byte identity backups."""
from __future__ import annotations
import argparse, hashlib, json, shutil
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;WORKSPACE=ROOT.parents[2];ENTRY=WORKSPACE/"entry"
TARGETS={"page":ENTRY/"src/main/ets/pages/Mvp05B1.ets","ability":ENTRY/"src/main/ets/gpuprobe/Mvp05B1Ability.ets"}
BACKUPS=ROOT/"artifacts/b1_app_adapter_backup"
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def apply():
    BACKUPS.mkdir(parents=True,exist_ok=True);state={}
    paths={"cmake":ENTRY/"src/main/cpp/CMakeLists.txt","module":ENTRY/"src/main/module.json5","pages":ENTRY/"src/main/resources/base/profile/main_pages.json",**TARGETS}
    for key,path in paths.items():
        backup=BACKUPS/key;existed=path.exists();state[key]={"path":str(path.relative_to(WORKSPACE)),"existed":existed,"backup_sha256":digest(path) if existed else None}
        if existed and not backup.exists():shutil.copy2(path,backup)
    cmake=paths["cmake"].read_text(encoding="utf-8")
    if "mvp05_b1_probe" not in cmake:
        addition='''\n# V3_MVP05_B1_BEGIN\nadd_library(mvp05_b1_probe SHARED "${SAM2_ROOT}/pc/structured_memory/v3_practical_u50/native/mvp05_b1_bridge.cpp" "${SAM2_ROOT}/pc/structured_memory/v3_practical_u50/native/mvp05_b1_mm.cpp")\ntarget_include_directories(mvp05_b1_probe PRIVATE "${SAM2_ROOT}/pc/structured_memory/v3_practical_u50/native")\ntarget_link_libraries(mvp05_b1_probe PRIVATE libace_napi.z.so libmindspore_lite_ndk.so)\n# V3_MVP05_B1_END\n'''
        paths["cmake"].write_text(cmake+addition,encoding="utf-8")
    module=paths["module"].read_text(encoding="utf-8")
    if "Mvp05B1Ability" not in module:
        needle='    ],\n    "requestPermissions"'
        addition='      ,{"name":"Mvp05B1Ability","srcEntry":"./ets/gpuprobe/Mvp05B1Ability.ets","metadata":[{"name":"ohos.networksecurity.config","resource":"$profile:network_config"}],"startWindowIcon":"$media:startIcon","startWindowBackground":"$color:start_window_background","exported":true}\n'
        if needle not in module:raise RuntimeError("module insertion point not found")
        paths["module"].write_text(module.replace(needle,addition+needle,1),encoding="utf-8")
    pages=json.loads(paths["pages"].read_text(encoding="utf-8"))
    if "pages/Mvp05B1" not in pages["src"]:
        pages["src"].append("pages/Mvp05B1");paths["pages"].write_text(json.dumps(pages,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    shutil.copy2(ROOT/"native/Mvp05B1.ets",TARGETS["page"]);shutil.copy2(ROOT/"native/Mvp05B1Ability.ets",TARGETS["ability"])
    (BACKUPS/"state.json").write_text(json.dumps(state,indent=2)+"\n",encoding="utf-8");print("B1 app adapter applied")
def restore():
    state=json.loads((BACKUPS/"state.json").read_text(encoding="utf-8"))
    for key,record in state.items():
        path=WORKSPACE/record["path"];backup=BACKUPS/key
        if record["existed"]:
            if not backup.is_file() or digest(backup)!=record["backup_sha256"]:raise RuntimeError(f"backup identity mismatch {key}")
            shutil.copy2(backup,path)
            if digest(path)!=record["backup_sha256"]:raise RuntimeError(f"restore identity mismatch {key}")
        elif path.exists():path.unlink()
    print("B1 app adapter restored")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--restore",action="store_true");a=p.parse_args();restore() if a.restore else apply()
