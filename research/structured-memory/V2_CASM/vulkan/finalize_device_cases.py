import json,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
def sha(p):return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def main():
    run=HERE/'device_results/app-20261129-164313-cases';status=json.loads((run/'structured_verification.json').read_text());assert status['case_pass']==76 and status['bit_mismatches']==0
    for folder in ('app-20261129-163955-caps','app-20261129-164131-async','app-20261129-164220-smoke','app-20261129-164313-cases'):assert (HERE/'device_results'/folder/'SUITE_COMPLETE.txt').exists()
    native=json.loads((HERE.parent/'native/results/delivery_sha256.json').read_text());rel='pc/structured_memory_v2/native/casm_native.hpp';assert sha(ROOT/rel)==native[rel]['sha256']
    source=['entry/src/main/cpp/CMakeLists.txt','entry/src/main/module.json5','entry/src/main/resources/base/profile/main_pages.json','entry/src/main/ets/pages/CasmMemory.ets','entry/src/main/ets/gpuprobe/CasmAbility.ets','entry/src/main/cpp/types/libcasm_memory_probe/index.d.ts','entry/build/default/outputs/default/entry-default-signed.hap']
    files=[p for p in HERE.rglob('*') if p.is_file() and p.name not in ('device_cases_sha256.json',) and 'CMakeFiles' not in p.parts]+[ROOT/s for s in source]
    manifest={p.relative_to(ROOT).as_posix():dict(sha256=sha(p),bytes=p.stat().st_size) for p in files}
    (HERE/'device_cases_sha256.json').write_text(json.dumps(manifest,indent=2))
    (HERE/'device_gate_status.json').write_text(json.dumps(dict(caps='PASS',async_two_submissions='PASS',smoke='2/2_PASS_BITWISE',cases='76/76_PASS_BITWISE',full_gpu_lifecycle='NOT_STARTED',formal_profiling='NOT_STARTED',minimum_capacity_search='NOT_STARTED',overall_sm4b='PAUSED_FOR_REVIEW'),indent=2))
    print('PASS; device-case delivery files hashed',len(manifest))
if __name__=='__main__':main()
