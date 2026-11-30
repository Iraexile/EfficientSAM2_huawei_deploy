import argparse,json
from pathlib import Path
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
HERE=Path(__file__).resolve().parent
class Handler(BaseHTTPRequestHandler):
 def do_GET(self):
  cfg=json.loads((HERE/'app_jobs.json').read_text());jobs=cfg['jobs']
  if self.path=='/suite.json':data=json.dumps([dict(name=j['name'],run=cfg['run'],files=j['files']) for j in jobs]).encode()
  else:
   parts=self.path.strip('/').split('/');job=next((j for j in jobs if j['name']==parts[0]),None)
   if len(parts)!=2 or job is None or parts[1] not in job['files']:self.send_error(404);return
   filename=parts[1]
   if filename=='job.txt':data=job['kind'].encode()
   elif filename=='life_config.txt':data=job['config'].encode()
   elif filename=='trace.bin':data=(HERE/'lifecycle_inputs'/(job['policy']+'.bin')).read_bytes()
   elif filename=='case.bin':data=(HERE/'cases'/(job['name']+'.bin')).read_bytes()
   else:data=(HERE/'spv'/(job.get('shader_prefix', 'life_' if job['kind']=='life' else '')+filename)).read_bytes()
  self.send_response(200);self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
 def do_PUT(self):
  parts=self.path.strip('/').split('/');cfg=json.loads((HERE/'app_jobs.json').read_text())
  if len(parts)<3 or parts[0]!='upload' or parts[1]!=cfg['run'] or any(x in ('.','..') for x in parts):self.send_error(400);return
  dst=HERE/'device_results'/cfg['run']
  rel=parts[2:]
  if len(rel)==2 and rel[1]=='gpu_case.bin':dst=dst/(rel[0]+'.gpu')
  else:dst=dst.joinpath(*rel)
  dst.parent.mkdir(parents=True,exist_ok=True)
  if 'chunked' in self.headers.get('Transfer-Encoding','').lower():
   chunks=[];total=0
   while True:
    line=self.rfile.readline();n=int(line.split(b';',1)[0].strip(),16)
    if n==0:
     while self.rfile.readline().strip():pass
     break
    total+=n
    if total>256*1024*1024:self.send_error(413);return
    chunk=self.rfile.read(n)
    if len(chunk)!=n or self.rfile.read(2)!=b'\r\n':self.send_error(400);return
    chunks.append(chunk)
   data=b''.join(chunks)
  else:
   n=int(self.headers.get('Content-Length','0'));data=self.rfile.read(n)
   if len(data)!=n:self.send_error(400);return
  dst.write_bytes(data);self.send_response(200);self.send_header('Content-Length','0');self.end_headers();print('SAVED',cfg['run'],'/'.join(rel),flush=True)
 def log_message(self,*args):pass
if __name__=='__main__':ThreadingHTTPServer(('127.0.0.1',8718),Handler).serve_forever()
