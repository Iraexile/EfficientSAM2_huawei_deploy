from pathlib import Path
import json,shutil
H=Path(__file__).resolve().parent;R=H.parents[2];B=H/'snapshots';B.mkdir(exist_ok=True)
for name in ('entry/src/main/cpp/CMakeLists.txt','entry/src/main/module.json5','entry/src/main/resources/base/profile/main_pages.json'):shutil.copy2(R/name,B/name.replace('/','_'))
s=(R/'pc/p4/native/p4_bridge.cpp').read_text();s=s.replace('#include "p4_graph.cpp"','#include "calibration.cpp"').replace('RunGpuFineGraph(base.c_str())','RunCalibration(base.c_str())').replace('p4_probe','p4_c2_probe');s=s.replace('int rc = RunCalibration(base.c_str());','int rc=20;try{rc=RunCalibration(base.c_str());}catch(const std::exception& e){printf("C2_FAILURE %s\\n",e.what());}')
(H/'native/c2_bridge.cpp').write_text(s)
s=(R/'entry/src/main/ets/pages/P4Profile.ets').read_text();s=s.replace('libp4_probe','libp4_c2_probe').replace('struct P4Profile','struct P4Calibration').replace("'/p4-profile'","'/p4-c2'").replace('maxLimit: 100 *','maxLimit: 64 *');(R/'entry/src/main/ets/pages/P4Calibration.ets').write_text(s)
s=(R/'entry/src/main/ets/gpuprobe/P4ProfileAbility.ets').read_text().replace('P4Profile','P4Calibration');(R/'entry/src/main/ets/gpuprobe/P4CalibrationAbility.ets').write_text(s)
types=R/'entry/src/main/cpp/types/libp4_c2_probe';types.mkdir(exist_ok=True)
for p in (R/'entry/src/main/cpp/types/libp4_probe').iterdir():
 if p.is_file():(types/p.name).write_text(p.read_text().replace('p4_probe','p4_c2_probe'))
p=R/'entry/src/main/module.json5';s=p.read_text();i=s.index('"abilities": [')+len('"abilities": [');s=s[:i]+'''\n{"name":"P4CalibrationAbility","srcEntry":"./ets/gpuprobe/P4CalibrationAbility.ets","exported":true,"metadata":[{"name":"ohos.networksecurity.config","resource":"$profile:network_config"}],"startWindowIcon":"$media:startIcon","startWindowBackground":"$color:start_window_background"},'''+s[i:];p.write_text(s)
p=R/'entry/src/main/resources/base/profile/main_pages.json';j=json.loads(p.read_text());j['src'].append('pages/P4Calibration');p.write_text(json.dumps(j,indent=2))
p=R/'entry/src/main/cpp/CMakeLists.txt';s=p.read_text();s+='''
if(OHOS_ARCH STREQUAL "arm64-v8a")
add_library(p4_c2_probe SHARED "${SAM2_ROOT}/pc/p4/checkpoint2/native/c2_bridge.cpp" "${SAM2_ROOT}/pc/p4/native/command_p4.cpp")
target_include_directories(p4_c2_probe PRIVATE "${SAM2_ROOT}/pc/p4/native" "${FINE_NCNN_ROOT}/src/src" "${FINE_NCNN_ROOT}/src/src/layer" "${FINE_NCNN_ROOT}/src/src/layer/vulkan" "${FINE_NCNN_BUILD}/src" "${SAM2_ROOT}/experiments/native")
target_compile_options(p4_c2_probe PRIVATE -O2)
target_link_libraries(p4_c2_probe PRIVATE "${FINE_NCNN_BUILD}/src/libncnn.a" "${SAM2_ROOT}/entry/libs/${OHOS_ARCH}/libomp.so" "${SAM2_ROOT}/dependencies/ncnn/ncnn-20261020-harmonyos-vulkan/${OHOS_ARCH}/lib/libSPIRV.a" "${SAM2_ROOT}/dependencies/ncnn/ncnn-20261020-harmonyos-vulkan/${OHOS_ARCH}/lib/libglslang.a" vulkan dl pthread libace_napi.z.so libhilog_ndk.z.so)
set_target_properties(p4_c2_probe PROPERTIES CXX_STANDARD 17 CXX_VISIBILITY_PRESET hidden)
target_link_options(p4_c2_probe PRIVATE "-Wl,--exclude-libs,ALL" "-Wl,-Bsymbolic")
endif()
''';p.write_text(s)
shutil.copy2(R/'pc/p4/server.py',H/'server.py');print('Independent C2 target prepared')
