from pathlib import Path
import datetime
import json
import shutil

H = Path(__file__).resolve().parent
R = H.parents[2]
NCNN = R / 'pc/structured_memory/gpu_fine_profile/ncnn_source_20261020/src/src/gpu.cpp'
text = NCNN.read_text(encoding='utf-8')
start = text.index('static void inject_local_size_xyz(')
end = text.index('VkShaderModule VulkanDevice::compile_shader_module(const uint32_t* spv_data, size_t spv_data_size, uint32_t local_size_x', start)
function = text[start:end].rstrip() + '\n'
inc = H / 'native/ncnn_local_size_inject.inc'
inc.write_text('// Extracted unchanged from the linked ncnn gpu.cpp by prepare_preflight.py.\n' + function, encoding='utf-8', newline='\n')

snap = H / 'source_snapshot'
snap.mkdir(parents=True, exist_ok=True)
for rel in ('entry/src/main/cpp/CMakeLists.txt', 'entry/src/main/ets/pages/P4Calibration.ets'):
    shutil.copy2(R / rel, snap / rel.replace('/', '__'))

assets = R / 'pc/p4/checkpoint2/assets'
cases = ('dynamic_topk_f007_l0_qk', 'dynamic_mtp_f007_l1_qk')
jobs = []
for case in cases:
    meta = json.loads((assets / case / 'meta.json').read_text())
    jobs.append({'name': case, 'source': str(assets / case), 'files': meta['files']})
run = 'qk-cf01-preflight-' + datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
cfg = {'run': run, 'scope': 'correctness_smoke_only', 'warmup': 0, 'measured': 0, 'jobs': jobs}
(H / 'jobs.json').write_text(json.dumps(cfg, indent=2), encoding='utf-8')

types = R / 'entry/src/main/cpp/types/libqk_cf01_preflight_probe'
types.mkdir(parents=True, exist_ok=True)
(types / 'Index.d.ts').write_text('export const run: (path: string) => string;\n', encoding='utf-8')
(types / 'oh-package.json5').write_text(json.dumps({
    'name': 'libqk_cf01_preflight_probe.so',
    'types': './Index.d.ts',
    'version': '1.0.0',
    'description': 'QK-CF-01 correctness-only Preflight bridge'
}, indent=2), encoding='utf-8')
print(run)
print(inc)
