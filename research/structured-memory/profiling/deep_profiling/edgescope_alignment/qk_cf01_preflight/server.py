from pathlib import Path
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
import json

H = Path(__file__).resolve().parent

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        cfg = json.loads((H / 'jobs.json').read_text())
        if self.path == '/suite.json':
            data = json.dumps([dict(name=j['name'], run=cfg['run'], files=j['files']) for j in cfg['jobs']]).encode()
        else:
            parts = self.path.strip('/').split('/')
            job = next((j for j in cfg['jobs'] if j['name'] == parts[0]), None)
            if len(parts) != 2 or job is None or parts[1] not in job['files']:
                self.send_error(404)
                return
            data = (Path(job['source']) / parts[1]).read_bytes()
        self.send_response(200)
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_PUT(self):
        cfg = json.loads((H / 'jobs.json').read_text())
        parts = self.path.strip('/').split('/')
        if len(parts) < 3 or parts[:2] != ['upload', cfg['run']] or any(p in ('.', '..') for p in parts):
            self.send_error(400)
            return
        if 'chunked' in self.headers.get('Transfer-Encoding', '').lower():
            blocks = []
            while True:
                n = int(self.rfile.readline().split(b';')[0], 16)
                if not n:
                    while self.rfile.readline().strip():
                        pass
                    break
                blocks.append(self.rfile.read(n))
                assert self.rfile.read(2) == b'\r\n'
            data = b''.join(blocks)
        else:
            data = self.rfile.read(int(self.headers.get('Content-Length', '0')))
        dst = H / 'device_results' / cfg['run']
        dst = dst.joinpath(*parts[2:])
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)
        self.send_response(200)
        self.send_header('Content-Length', '0')
        self.end_headers()
        print('SAVED', str(dst.relative_to(H)), flush=True)

    def log_message(self, *args):
        pass

if __name__ == '__main__':
    ThreadingHTTPServer(('127.0.0.1', 8719), Handler).serve_forever()
