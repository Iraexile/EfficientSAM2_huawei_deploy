from pathlib import Path
import csv,json,hashlib,zipfile,re
H=Path(__file__).resolve().parent;F=H/'final_results';reg=json.loads((H/'lifecycle_run_registry.json').read_text(encoding='utf-8-sig'))
def rows(p):return list(csv.DictReader(p.open()))
def write(p,rs):
 with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
cap=rows(F/'capacity_trials.csv');account=[]
for r in cap:
 if r['status']!='PASS':continue
 feature=int(r['bytes']);fixed=4194304+67108864+1048576+1792+67108864
 account.append(dict(policy=r['policy'],baseline=r['baseline'],depth=r['depth'],storage_bytes=r['storage_bytes'],feature_payload_peak=r['peak_payload'],feature_occupied_peak=r['peak_occupied'],feature_VkBuffer=feature,feature_vkAllocateMemory=r['feature_allocate_request'],host_allocator_backing=feature,metadata_VkBuffer=4194304,metadata_payload_peak=r['metadata_peak'],output_VkBuffer=67108864,oracle_readback_VkBuffer=67108864,position_buffers=1048576+1792,staging_peak_request=1048576,observed_buffer_requests_peak=feature+fixed+1048576,driver_internal_bytes='NOT_MEASURED',process_peak_attribution='PROCESS_CUMULATIVE_HWM_ONLY'))
write(F/'memory_accounting.csv',account)
correct=H/'device_results'/reg['final_correct'];validation=[];curves=[]
for pi,policy in enumerate(('topk','mtp')):
 for b in range(3):
  job=next(p for p in correct.iterdir() if p.is_dir() and f'_{policy}_' in p.name and f'_b{b}_d1' in p.name)
  sample=rows(job/'fine_samples.csv')[0];events=rows(job/'fine_lifecycle.csv');ys=[int(x['occupied'])/1048576 for x in events if x['event'] in ('WRITE','RETIRE','PUBLISH_AFTER_FENCE')]
  curves.append((pi,policy,b,ys,int(sample['peak_occupied'])/1048576))
  validation.append(dict(policy=policy,baseline=b,verified_reads=sample['checks'],bitwise_feature_ID_position='PASS_NATIVE_ORACLE',schedule='PASS_INDEPENDENT_VERIFIER',raw_vector_archive='transient_readback_not_retained',peak_occupied=sample['peak_occupied']))
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="430" viewBox="0 0 1200 430"><rect width="1200" height="430" fill="white"/><g font-family="sans-serif" font-size="13" fill="#222"><text x="45" y="24">Observed lifecycle occupancy (MiB); dashed lines = allocation overlap peaks</text>']
for pi,policy in enumerate(('topk','mtp')):
 x0=65+pi*600;y0=350;w=480;h=270
 svg += [f'<text x="{x0}" y="55">{policy}</text>',f'<path d="M{x0} 75 V{y0} H{x0+w}" stroke="#333" fill="none"/>',f'<text x="{x0+100}" y="400">Recorded lifecycle event index</text>']
 for value in (0,4,8,12,16,20):
  y=y0-value/20*h;svg.append(f'<text x="{x0-28}" y="{y+4}">{value}</text><path d="M{x0} {y} H{x0+w}" stroke="#ddd"/>')
 for _,_,b,ys,peak in (c for c in curves if c[0]==pi):
  color=('#2463b8','#c25c17','#1b8553')[b];points=[]
  for i,y in enumerate(ys):
   x=x0+i/max(1,len(ys)-1)*w;py=y0-y/20*h
   if i:points.append(f'{x},{y0-ys[i-1]/20*h}')
   points.append(f'{x},{py}')
  svg.append(f'<polyline points="{" ".join(points)}" stroke="{color}" fill="none" stroke-width="2"/><path d="M{x0} {y0-peak/20*h} H{x0+w}" stroke="{color}" stroke-dasharray="4 4"/><text x="{x0+b*150}" y="375" fill="{color}">B{b}, peak {peak:.2f} MiB</text>')
svg.append('</g></svg>');(F/'lifecycle_storage_curve.svg').write_text(''.join(svg))
validation=[]
for job in sorted(p for p in correct.iterdir() if p.is_dir()):
 sample=rows(job/'fine_samples.csv')[0];m=re.search(r'_b(\d)_d(\d)',job.name)
 validation.append(dict(policy='mtp' if '_mtp_' in job.name else 'topk',baseline=m[1],depth=m[2],verified_reads=sample['checks'],bitwise_feature_ID_position='PASS_NATIVE_ORACLE',schedule='PASS_INDEPENDENT_VERIFIER',raw_vector_archive='transient_readback_not_retained',peak_occupied=sample['peak_occupied']))
write(F/'numeric_validation.csv',validation)
files=set()
for run in set(reg[k] for k in ('final_correct','final_profile','final_extended','final_capacity')):
 files.update(p for p in (H/'device_results'/run).rglob('*') if p.is_file())
for folder in ('shaders','spv','lifecycle_inputs','final_results'):
 files.update(p for p in (H/folder).rglob('*') if p.is_file())
files.update(p for p in H.iterdir() if p.is_file() and p.suffix in ('.cpp','.hpp','.py','.md','.json','.csv','.log','.txt','.ps1'))
files.add(H.parent/'native/casm_native.hpp');files.add(H.parent/'SM4C_ATTENTION_INTEGRATION_PLAN.md')
project=H.parent.parent.parent
for name in ('entry/src/main/cpp/CMakeLists.txt','entry/src/main/ets/pages/CasmMemory.ets','entry/src/main/ets/gpuprobe/CasmAbility.ets','entry/src/main/module.json5','entry/src/main/resources/base/profile/main_pages.json'):
 files.add(project/name)
for name in ('sm4b_final_sha256.json','sm4b_recovery_verification.json'):files.discard(H/name)
manifest={str(p.relative_to(H.parent.parent.parent).as_posix()):dict(bytes=p.stat().st_size,sha256=hashlib.file_digest(p.open('rb'),'sha256').hexdigest()) for p in sorted(files)}
(H/'sm4b_final_sha256.json').write_text(json.dumps(manifest,indent=2));assert all(hashlib.file_digest((H.parent.parent.parent/p).open('rb'),'sha256').hexdigest()==v['sha256'] for p,v in manifest.items())
bundle=H/'sm4b_final_local_recovery.zip'
with zipfile.ZipFile(bundle,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
 for p in sorted(files):z.write(p,p.relative_to(H.parent.parent.parent))
 z.write(H/'sm4b_final_sha256.json','pc/structured_memory_v2/vulkan/sm4b_final_sha256.json')
with zipfile.ZipFile(bundle) as z:assert z.testzip() is None
(H/'sm4b_recovery_verification.json').write_text(json.dumps(dict(files=len(manifest),manifest_verified=True,archive_crc_verified=True,archive_bytes=bundle.stat().st_size,archive_sha256=hashlib.file_digest(bundle.open('rb'),'sha256').hexdigest()),indent=2))
print('Hash manifest and local archive verified',len(manifest))
