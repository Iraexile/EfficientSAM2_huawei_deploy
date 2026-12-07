"""USB-reverse server for the independent MVP-03-B queue (port 8720)."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit, parse_qs, unquote
import json

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
QUEUE = ROOT / "artifacts/queue"
RESULTS = ROOT / "results/raw"


def suites():
    return sorted(path.name for path in QUEUE.iterdir() if path.is_dir() and (path / "suite.txt").is_file()) if QUEUE.is_dir() else []


def safe_file(root, relative):
    path = (root / relative).resolve()
    return path if path.is_file() and root.resolve() in path.parents else None


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        parsed = urlsplit(self.path)
        if parsed.path == "/suites.json":
            jobs = []
            shared_cache_announced = set()
            for name in suites():
                root = QUEUE / name
                files = [{"path": str(path.relative_to(root)).replace("\\", "/"), "bytes": path.stat().st_size}
                         for path in sorted(root.rglob("*")) if path.is_file()]
                meta = json.loads((root / "suite.json").read_text(encoding="utf-8"))
                cache_tag = meta.get("cache_tag")
                if meta.get("shared_cache") and cache_tag in shared_cache_announced:
                    # Identical hard-linked inputs are already fetched by the first job.
                    # Avoid repeating the same large manifest for every ABBA repetition.
                    files = []
                elif meta.get("shared_cache"):
                    shared_cache_announced.add(cache_tag)
                jobs.append({"suite": name, "files": files, **meta})
            data = json.dumps(jobs).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        parts = parsed.path.strip("/").split("/")
        if len(parts) < 3 or parts[0] != "file" or parts[1] not in suites():
            self.send_error(404)
            return
        source = safe_file(QUEUE / parts[1], unquote("/".join(parts[2:])))
        query = parse_qs(parsed.query)
        offset = int(query.get("offset", ["0"])[0])
        size = int(query.get("size", ["0"])[0])
        if source is None or offset < 0 or size <= 0 or size > 4 * 1024 * 1024 or offset + size > source.stat().st_size:
            self.send_error(400)
            return
        self.send_response(200)
        self.send_header("Content-Length", str(size))
        self.end_headers()
        with source.open("rb") as handle:
            handle.seek(offset)
            remaining = size
            while remaining:
                chunk = handle.read(min(1024 * 1024, remaining))
                self.wfile.write(chunk)
                remaining -= len(chunk)

    def do_PUT(self):
        parts = self.path.strip("/").split("/")
        if (len(parts) != 3 or parts[0] != "upload" or parts[1] not in suites()
                or parts[2] not in {"probe.txt", "samples.csv", "app_error.txt", "video_report.txt"}
                and not (parts[2].startswith("diag_") and parts[2].endswith(".bin"))):
            self.send_error(404)
            return
        size = int(self.headers.get("Content-Length", "0"))
        if size <= 0 or size > 32 * 1024 * 1024:
            self.send_error(413)
            return
        dest = RESULTS / parts[1]
        dest.mkdir(parents=True, exist_ok=True)
        (dest / parts[2]).write_bytes(self.rfile.read(size))
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"OK")

    def log_message(self, *args):
        pass


print("MVP-03-B server 127.0.0.1:8720 suites=", suites(), flush=True)
ThreadingHTTPServer(("127.0.0.1", 8720), Handler).serve_forever()
