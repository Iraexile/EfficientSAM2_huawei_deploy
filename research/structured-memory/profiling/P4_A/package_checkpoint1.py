from pathlib import Path
import csv,json,hashlib,zipfile,shutil
H=Path(__file__).resolve().parent;R=H.parents[1];assert json.loads((H/'checkpoint_verification.json').read_text())['status']=='PASS';assert json.loads((H/'results/summary.json').read_text())['cases']==25
binary=R/'entry/build/default/intermediates/cmake/default/obj/arm64-v8a/libp4_probe.so';(H/'binary').mkdir(exist_ok=True);shutil.copy2(binary,H/'binary/libp4_probe.so')
dependencies=[R/'pc/structured_memory/gpu_fine_profile/ncnn_source_20261020/build-ohos-arm64/src/libncnn.a',R/'dependencies/ncnn/ncnn-20261020-harmonyos-vulkan/arm64-v8a/lib/libSPIRV.a',R/'dependencies/ncnn/ncnn-20261020-harmonyos-vulkan/arm64-v8a/lib/libglslang.a']
(H/'linked_library_sha256.json').write_text(json.dumps({str(p.relative_to(R)):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in dependencies},indent=2))
files=[]
for p in H.rglob('*'):
 if not p.is_file() or any(x in ('plot_deps','__pycache__') for x in p.relative_to(H).parts) or p.name in ('delivery_sha256.json','recovery_verification.json','p4_checkpoint1_recovery.zip') or p.suffix=='.jpeg':continue
 files.append(p)
for name in ('entry/src/main/cpp/CMakeLists.txt','entry/src/main/ets/pages/P4Profile.ets','entry/src/main/ets/gpuprobe/P4ProfileAbility.ets','entry/src/main/module.json5','entry/src/main/resources/base/profile/main_pages.json'):
 files.append(R/name)
files.extend(p for p in (R/'entry/src/main/cpp/types/libp4_probe').iterdir() if p.is_file())
manifest={str(p.relative_to(R).as_posix()):dict(bytes=p.stat().st_size,sha256=hashlib.file_digest(p.open('rb'),'sha256').hexdigest()) for p in sorted(set(files))};(H/'delivery_sha256.json').write_text(json.dumps(manifest,indent=2))
assert all(hashlib.file_digest((R/p).open('rb'),'sha256').hexdigest()==v['sha256'] for p,v in manifest.items())
archive=H/'p4_checkpoint1_recovery.zip'
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
 for name in manifest:z.write(R/name,name)
 z.write(H/'delivery_sha256.json','pc/p4/delivery_sha256.json')
with zipfile.ZipFile(archive) as z:assert z.testzip() is None
(H/'recovery_verification.json').write_text(json.dumps(dict(files=len(manifest),hash_verified=True,archive_crc_verified=True,archive_bytes=archive.stat().st_size,archive_sha256=hashlib.file_digest(archive.open('rb'),'sha256').hexdigest(),scope='P4 checkpoint1; original assets retained locally and referenced by hashes'),indent=2));print('P4 local recovery verified',len(manifest))
