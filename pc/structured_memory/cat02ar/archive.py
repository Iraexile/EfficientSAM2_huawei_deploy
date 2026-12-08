"""Archive only public research text, with hashes of exact LF bytes."""
import hashlib,json,subprocess,ast
from pathlib import Path
p=Path('pc/structured_memory/cat02ar')
sources=[]
for commit,path,expected in [
('983d0b77084267391f333430d119769f19ee452a','pc/structured_memory/cat02a/CAT02A_RESEARCH_REPORT.md','dc0d39c0e2a3c1d813f657988bafd26e83da230e00a066c060ce3db096206d1d'),
('983d0b77084267391f333430d119769f19ee452a','pc/structured_memory/cat02a/CAT02B_EXPERIMENT_PROPOSAL.md','94e9c024c934edf3c382df34b6a5183fcae3ad5dc62623aba68369d4e941688a'),
('7c21e3f48254ace07c2ecd93421335247fc52bbd','pc/structured_memory/cat01/CAT01_REPORT.md','37420eee83e589377de34a58330eacbf34f3cc02a0d49ea51f517de4c1510fed'),
('ef3b0755dd73475fe58a8f9646f7cbaa2aaedf7a','pc/structured_memory/cat00/CAT00_REPORT.md',None)]:
    raw=subprocess.check_output(['git','show',commit+':'+path]);sha=hashlib.sha256(raw).hexdigest()
    if expected:assert sha==expected
    sources.append(dict(commit=commit,path=path,sha256=sha,source='fixed local Git blob; CAT02A report additionally fetched through GitHub connector'))
(p/'evidence/sources.json').write_text(json.dumps(dict(repo_id=1470223827,protocol_commit='7cb657f255f51423e608fca3f0fa49d08f4b9202',
    bootstrap='verified',recover='partial',recover_error='FORBIDDEN: /repos/Iraexile/EfficientSAM2_huawei_deploy/issues/9/comments',
    executable=False,formal_result=False,sources=sources,
    additional_remote_read=dict(commit='019639c7a761c401744405da93b1cbc85a312905',path='pc/structured_memory/kvr011_six_video/KVR011_REPORT.md',expected_sha256='aa46a902e2f28c9e69c3537f08954440f0e9cadf39eeb3ee5f50b58211f3fb40',status='content read through GitHub connector; raw hash not independently recalculated in this run')
),indent=2)+'\n',encoding='utf-8',newline='\n')
files=sorted(f for f in p.rglob('*') if f.is_file() and f.suffix in ('.py','.cpp','.md','.json','.csv') and f.name!='finalize.py')
for f in files:
    raw=(f.read_bytes().decode('utf-8-sig').replace('\r\n','\n').rstrip('\n')+'\n').encode('utf-8')
    f.write_bytes(raw)
    assert b'C:\\Users\\hp' not in raw and (b'D:/' + b'EfficientSAM2_CAT01_private') not in raw,f
    if f.suffix=='.py':ast.parse(raw.decode('utf-8'),filename=str(f))
    if f.suffix=='.json':json.loads(raw)
manifest=''.join(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+f.relative_to(p).as_posix()+'\n' for f in files)
(p/'SHA256SUMS').write_text(manifest,encoding='utf-8',newline='\n')
subprocess.run(['git','add','--','.gitignore']+[str(f) for f in files]+[str(p/'SHA256SUMS')],check=True)
for f in files+[p/'SHA256SUMS']:
    staged=subprocess.check_output(['git','show',':'+f.as_posix()])
    assert staged==f.read_bytes(),f
print(json.dumps(dict(files=len(files)+1,bytes=sum(f.stat().st_size for f in files),
                     report_sha256=hashlib.sha256((p/'CAT02AR_RESEARCH_REPORT.md').read_bytes()).hexdigest(),
                     algorithm_sha256=hashlib.sha256((p/'CAT02AR_ALGORITHM.md').read_bytes()).hexdigest(),
                     manifest_sha256=hashlib.sha256((p/'SHA256SUMS').read_bytes()).hexdigest())))
