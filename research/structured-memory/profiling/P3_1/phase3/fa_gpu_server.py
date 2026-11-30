"""Isolated USB-reverse server for Phase 3 FP32 attention correctness smokes."""
from pathlib import Path
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from urllib.parse import urlparse, unquote
import json

HERE = Path(__file__).resolve().parent
SERVE_ROOT = HERE / "device_models"
RESULTS = HERE / "device_results"
CONFIG = HERE / "device_run.json"
RESULTS.mkdir(parents=True, exist_ok=True)


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(SERVE_ROOT), **kwargs)

    def do_GET(self):
        if self.path == "/suite.json":
            config = json.loads(CONFIG.read_text(encoding="utf-8"))
            jobs = []
            for name in config["graphs"]:
                files = json.loads((SERVE_ROOT / name / "files.json").read_text(encoding="utf-8"))
                jobs.append({"name": name, "run": config["run"], "files": files})
            body = json.dumps(jobs).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        super().do_GET()

    def do_PUT(self):
        rel = unquote(urlparse(self.path).path).removeprefix("/upload/")
        if not self.path.startswith("/upload/") or ".." in Path(rel).parts or Path(rel).is_absolute():
            self.send_error(400)
            return
        dst = RESULTS / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        n = int(self.headers.get("Content-Length", "0"))
        if n > 256 * 1024 * 1024:
            self.send_error(413)
            return
        with dst.open("wb") as f:
            while n:
                chunk = self.rfile.read(min(n, 1 << 20))
                if not chunk:
                    break
                f.write(chunk)
                n -= len(chunk)
        self.send_response(200 if n == 0 else 400)
        self.send_header("Content-Length", "0")
        self.end_headers()
        print("SAVED", rel, flush=True)

    def log_message(self, fmt, *args):
        if self.command == "PUT" or args and str(args[1]) != "200":
            print(fmt % args, flush=True)


def main():
    print("Phase 3 FA server 127.0.0.1:8715; models ->", SERVE_ROOT,
          "; uploads ->", RESULTS, flush=True)
    ThreadingHTTPServer(("127.0.0.1", 8715), Handler).serve_forever()


if __name__ == "__main__":
    main()
