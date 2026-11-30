from pathlib import Path
import csv
import hashlib
import json
import shutil
import zipfile

H = Path(__file__).resolve().parent
R = H.parents[2]
OUT = H / 'artifacts'
OUT.mkdir(exist_ok=True)
FROZEN = H / 'frozen_source'
FROZEN.mkdir(exist_ok=True)

def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def record(role, path, copied_name=None):
    dst = OUT / (copied_name or path.name)
    if path.resolve() != dst.resolve():
        shutil.copy2(path, dst)
    return {'role': role, 'source_path': str(path), 'artifact_path': str(dst), 'bytes': dst.stat().st_size, 'sha256': sha256(dst)}

hap = R / 'entry/build/default/outputs/default/entry-default-signed.hap'
hap_record = record('signed_HAP', hap, 'qk-cf01-preflight-signed.hap')
with zipfile.ZipFile(OUT / 'qk-cf01-preflight-signed.hap') as z:
    names = [n for n in z.namelist() if n.endswith('/libqk_cf01_preflight_probe.so') or n == 'libqk_cf01_preflight_probe.so']
    if len(names) != 1:
        raise RuntimeError('Expected exactly one Preflight runner in HAP: ' + repr(names))
    runner_bytes = z.read(names[0])
runner = OUT / 'libqk_cf01_preflight_probe.from_hap.so'
runner.write_bytes(runner_bytes)
stripped = R / 'entry/build/default/intermediates/stripped_native_libs/default/arm64-v8a/libqk_cf01_preflight_probe.so'
if runner_bytes != stripped.read_bytes():
    raise RuntimeError('HAP runner differs from stripped build output')

ncnn_root = R / 'pc/structured_memory/gpu_fine_profile/ncnn_source_20261020'
paths = [
    ('runner_unstripped', R / 'entry/build/default/intermediates/cmake/default/obj/arm64-v8a/libqk_cf01_preflight_probe.so'),
    ('runner_stripped', stripped),
    ('ncnn_static_library', ncnn_root / 'build-ohos-arm64/src/libncnn.a'),
    ('openmp_runtime', R / 'entry/libs/arm64-v8a/libomp.so'),
    ('SPIRV_library', R / 'dependencies/ncnn/ncnn-20261020-harmonyos-vulkan/arm64-v8a/lib/libSPIRV.a'),
    ('glslang_library', R / 'dependencies/ncnn/ncnn-20261020-harmonyos-vulkan/arm64-v8a/lib/libglslang.a'),
    ('preflight_source', H / 'native/qk_preflight.cpp'),
    ('preflight_bridge', H / 'native/qk_preflight_bridge.cpp'),
    ('ncnn_local_size_injection_snapshot', H / 'native/ncnn_local_size_inject.inc'),
    ('command_instrumentation', R / 'pc/p4/native/command_p4.cpp'),
    ('command_instrumentation_header', R / 'pc/p4/native/p4_hook.h'),
    ('application_page', R / 'entry/src/main/ets/pages/P4Calibration.ets'),
    ('application_CMake', R / 'entry/src/main/cpp/CMakeLists.txt'),
    ('ncnn_gpu_source', ncnn_root / 'src/src/gpu.cpp'),
    ('ncnn_pipeline_source', ncnn_root / 'src/src/pipeline.cpp'),
    ('ncnn_pipeline_cache_source', ncnn_root / 'src/src/pipelinecache.cpp'),
    ('ncnn_sdpa_source', ncnn_root / 'src/src/layer/vulkan/sdpa_vulkan.cpp'),
    ('embedded_shader_header', ncnn_root / 'build-ohos-arm64/src/layer/vulkan/shader/sdpa_cross.comp.hex.h'),
    ('ncnn_platform_header', ncnn_root / 'build-ohos-arm64/src/platform.h'),
]
members = [record(role, path) for role, path in paths]
runner_record = {'role': 'runner_from_signed_HAP', 'source_path': str(hap) + '!' + names[0], 'artifact_path': str(runner),
                 'bytes': runner.stat().st_size, 'sha256': sha256(runner)}
members.insert(0, runner_record)
members.insert(0, hap_record)
composite_members = [{'role': m['role'], 'artifact_name': Path(m['artifact_path']).name, 'bytes': m['bytes'], 'sha256': m['sha256']} for m in members]
canonical = json.dumps({'kind': 'QK_CF01_BUILD_COMPOSITE', 'members': composite_members}, sort_keys=True,
                       separators=(',', ':')).encode('utf-8')
(OUT / 'build_composite_manifest.json').write_bytes(canonical)
manifest = {
    'build_sha256': hap_record['sha256'],
    'build_sha256_definition': 'SHA-256 of the actual signed HAP installed on Mate 80',
    'build_composite_sha256': hashlib.sha256(canonical).hexdigest(),
    'build_composite_definition': 'SHA-256 of canonical JSON build_composite_manifest.json containing HAP, HAP-extracted runner, libraries and source/config files',
    'hap_member': names[0], 'runner_matches_stripped_output': True,
    'build_config': {'product': 'default', 'architecture': 'arm64-v8a', 'build_command': 'hvigorw.bat --mode module -p product=default assembleHap --no-daemon',
                     'CXX_STANDARD': 17, 'compile_options': ['-O2'], 'CXX_VISIBILITY_PRESET': 'hidden',
                     'link_options': ['-Wl,--exclude-libs,ALL', '-Wl,-Bsymbolic'],
                     'DEVECO_SDK_HOME': r'D:\DevEco Studio\sdk', 'JAVA_HOME': r'D:\DevEco Studio\jbr'},
    'ncnn_version': '1.0.20261127', 'ncnn_library': str(ncnn_root / 'build-ohos-arm64/src/libncnn.a'),
    'members': members,
}
(OUT / 'build_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
with (H / 'QK_CF01_HASH_AUDIT.csv').open('a', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    for m in members:
        w.writerow(['build_member', 'QK_CURRENT', m['artifact_path'], m['bytes'], m['sha256'], 'COMPUTED_THIS_RUN', m['role']])
    w.writerow(['build', 'QK_CURRENT', hap_record['artifact_path'], hap_record['bytes'], hap_record['sha256'],
                'COMPUTED_THIS_RUN', manifest['build_sha256_definition']])
    w.writerow(['build_composite', 'QK_CURRENT', str(OUT / 'build_composite_manifest.json'), len(canonical), manifest['build_composite_sha256'],
                'COMPUTED_THIS_RUN', manifest['build_composite_definition']])
print(json.dumps({'build_sha256': manifest['build_sha256'], 'build_composite_sha256': manifest['build_composite_sha256'],
                  'runner_sha256': runner_record['sha256'], 'ncnn_version': manifest['ncnn_version']}, indent=2))
