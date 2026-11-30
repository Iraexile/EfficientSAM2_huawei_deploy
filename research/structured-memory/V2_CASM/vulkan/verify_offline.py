import csv,subprocess,hashlib,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
rows=[]
for r in csv.DictReader((HERE/'case_manifest.csv').open()):
    name=r['case'];src=HERE/'cases'/f'{name}.bin';dst=HERE/'cases'/f'{name}.cpu';ref=HERE/'cases'/f'{name}.expected'
    subprocess.run([str(HERE/'cpu_reference.exe'),str(src),str(dst)],check=True)
    assert dst.read_bytes()==ref.read_bytes(),name
    rows.append(dict(case=name,native_cpu='PASS_BITWISE',vulkan_gpu='WAITING_DEVICE',sha256=hashlib.file_digest(dst.open('rb'),'sha256').hexdigest()))
with (HERE/'offline_reference.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
(HERE/'offline_status.json').write_text(json.dumps(dict(native_cpu_cases=len(rows),native_cpu_pass=len(rows),gpu_executed=0,arm64_built=(HERE/'build_ohos/casm_memory_probe').exists(),device_status='WAITING_DEVICE'),indent=2));print('Native CPU bitwise PASS',len(rows),'GPU WAITING_DEVICE')
