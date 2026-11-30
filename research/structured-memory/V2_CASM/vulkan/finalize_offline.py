import csv,hashlib,json
from pathlib import Path
HERE=Path(__file__).resolve().parent;PARENT=HERE.parent;ROOT=PARENT.parents[1]
def sha(p):return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def main():
    status=json.loads((HERE/'offline_status.json').read_text());assert status['native_cpu_pass']==76 and status['gpu_executed']==0
    for row in csv.DictReader((HERE/'case_manifest.csv').open()):
        name=row['case'];assert sha(HERE/'cases'/f'{name}.bin')==row['input_sha256'];assert sha(HERE/'cases'/f'{name}.expected')==row['expected_sha256'];assert (HERE/'cases'/f'{name}.cpu').read_bytes()==(HERE/'cases'/f'{name}.expected').read_bytes()
    abi=json.loads((HERE/'spirv_abi.json').read_text());assert len(abi)==3 and all(r['status']=='PASS' for r in abi)
    binary=(HERE/'device/casm_memory_probe').read_bytes();assert binary[:4]==b'\x7fELF' and binary[4:6]==b'\x02\x01' and int.from_bytes(binary[18:20],'little')==183
    prior=json.loads((PARENT/'native/results/delivery_sha256.json').read_text());rel='pc/structured_memory_v2/native/casm_native.hpp';assert sha(ROOT/rel)==prior[rel]['sha256']
    original=json.loads((PARENT/'assets_sha256.json').read_text())
    for rel,info in original.items():
        if '/vendor/' in rel or '/checkpoints/' in rel:assert sha(ROOT/rel)==info['sha256']
    files=[p for p in HERE.rglob('*') if p.is_file() and p.name!='offline_delivery_sha256.json' and 'CMakeFiles' not in p.parts]
    files.append(PARENT/'SM4A_ACCEPTANCE_STATUS.md')
    manifest={p.relative_to(ROOT).as_posix():dict(sha256=sha(p),bytes=p.stat().st_size) for p in files}
    (HERE/'offline_delivery_sha256.json').write_text(json.dumps(manifest,indent=2));print('PASS offline B0 verified; GPU not run; hashed files',len(manifest))
if __name__=='__main__':main()
