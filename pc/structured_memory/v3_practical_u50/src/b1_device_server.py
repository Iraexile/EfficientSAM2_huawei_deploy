"""USB-reverse server for signed B.1 prebuilt-model suites (port 8720)."""
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit,parse_qs,unquote
import json
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;QUEUE=ROOT/"artifacts/b1_queue";RESULTS=ROOT/"results/raw/b1/cpu"
def suites():return sorted(p.name for p in QUEUE.iterdir() if p.is_dir() and (p/"suite.txt").is_file()) if QUEUE.is_dir() else []
def safe_file(root,relative):
    p=(root/relative).resolve();return p if p.is_file() and root.resolve() in p.parents else None
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        parsed=urlsplit(self.path)
        if parsed.path=="/suites.json":
            jobs=[]
            for name in suites():
                root=QUEUE/name;files=[{"path":str(p.relative_to(root)).replace("\\","/"),"bytes":p.stat().st_size} for p in sorted(root.rglob("*")) if p.is_file()]
                meta=json.loads((root/"suite.json").read_text(encoding="utf-8"));jobs.append({"suite":name,"files":files,**meta})
            data=json.dumps(jobs).encode();self.send_response(200);self.send_header("Content-Length",str(len(data)));self.end_headers();self.wfile.write(data);return
        parts=parsed.path.strip("/").split("/")
        if len(parts)<3 or parts[0]!="file" or parts[1] not in suites():self.send_error(404);return
        source=safe_file(QUEUE/parts[1],unquote("/".join(parts[2:])));q=parse_qs(parsed.query);offset=int(q.get("offset",["0"])[0]);size=int(q.get("size",["0"])[0])
        if source is None or offset<0 or size<=0 or size>4*1024*1024 or offset+size>source.stat().st_size:self.send_error(400);return
        self.send_response(200);self.send_header("Content-Length",str(size));self.end_headers()
        with source.open("rb") as f:
            f.seek(offset);remaining=size
            while remaining:
                chunk=f.read(min(1024*1024,remaining));self.wfile.write(chunk);remaining-=len(chunk)
    def do_PUT(self):
        parts=self.path.strip("/").split("/")
        if len(parts)!=3 or parts[0]!="upload" or parts[1] not in suites() or parts[2] not in {"probe.txt","samples.csv","app_error.txt"}:self.send_error(404);return
        size=int(self.headers.get("Content-Length","0"))
        if size<=0 or size>32*1024*1024:self.send_error(413);return
        dest=RESULTS/parts[1];dest.mkdir(parents=True,exist_ok=True);(dest/parts[2]).write_bytes(self.rfile.read(size));self.send_response(200);self.end_headers();self.wfile.write(b"OK")
    def log_message(self,*args):pass
print("MVP05 B1 server 127.0.0.1:8720 suites=",suites(),flush=True);ThreadingHTTPServer(("127.0.0.1",8720),Handler).serve_forever()
