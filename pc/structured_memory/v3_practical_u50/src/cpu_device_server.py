"""USB-reverse server for signed MVP05 CPU app jobs (port 8719)."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit, parse_qs
import json

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
QUEUE = ROOT / "artifacts/cpu_queue"
RESULTS = ROOT / "results/raw/phase_a/cpu"


def graphs():
    return sorted(p.name for p in QUEUE.iterdir() if p.is_dir() and (p / "model.ms").is_file()) if QUEUE.is_dir() else []


def metadata(name):
    path = QUEUE / name / "job.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"warmup": 0, "samples": 1, "threads": 4}


def allowed_file(filename):
    return (filename in {"model.ms", "case.txt", "ref_output_0.bin", "alternate_ref_output_0.bin"}
            or filename.startswith("input_") or filename.startswith("alternate_input_"))


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        parsed = urlsplit(self.path)
        if parsed.path == "/suite.json":
            jobs = []
            for name in graphs():
                files = [{"name": f.name, "bytes": f.stat().st_size} for f in sorted((QUEUE / name).iterdir())
                         if f.is_file() and allowed_file(f.name)]
                jobs.append({"graph": name, "files": files, **metadata(name)})
            data = json.dumps(jobs).encode()
            self.send_response(200); self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data); return
        parts = parsed.path.strip("/").split("/")
        if len(parts) != 3 or parts[0] != "file" or parts[1] not in graphs() or not allowed_file(parts[2]):
            self.send_error(404); return
        _, name, filename = parts
        source = QUEUE / name / filename
        query = parse_qs(parsed.query); offset = int(query.get("offset", ["0"])[0]); size = int(query.get("size", ["0"])[0])
        if not source.is_file() or offset < 0 or size <= 0 or size > 4 * 1024 * 1024 or offset + size > source.stat().st_size:
            self.send_error(400); return
        self.send_response(200); self.send_header("Content-Length", str(size)); self.end_headers()
        with source.open("rb") as handle:
            handle.seek(offset); remaining = size
            while remaining:
                chunk = handle.read(min(1024 * 1024, remaining)); self.wfile.write(chunk); remaining -= len(chunk)

    def do_PUT(self):
        parts = self.path.strip("/").split("/")
        if len(parts) != 3 or parts[0] != "upload" or parts[1] not in graphs() or parts[2] not in {"probe.txt", "samples.csv", "output_0.bin", "app_error.txt"}:
            self.send_error(404); return
        size = int(self.headers.get("Content-Length", "0"))
        if size <= 0 or size > 16 * 1024 * 1024:
            self.send_error(413); return
        destination = RESULTS / parts[1]; destination.mkdir(parents=True, exist_ok=True)
        (destination / parts[2]).write_bytes(self.rfile.read(size))
        self.send_response(200); self.end_headers(); self.wfile.write(b"OK")

    def log_message(self, *args):
        pass


print("MVP05 CPU server 127.0.0.1:8719 queue=", graphs(), flush=True)
ThreadingHTTPServer(("127.0.0.1", 8719), Handler).serve_forever()
