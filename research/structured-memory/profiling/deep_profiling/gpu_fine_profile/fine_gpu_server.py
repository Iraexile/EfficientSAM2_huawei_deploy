"""USB-reverse server for isolated fine GPU profiling; never writes old GPU results."""
from pathlib import Path
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from urllib.parse import urlparse, unquote
import json

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[2]
SERVE_ROOT = WORKSPACE / "experiments" / "artifacts" / "gpu-suite"
RESULTS = WORKSPACE / "pc" / "device_results" / "gpu_fine_profile"
RESULTS.mkdir(parents=True, exist_ok=True)
CONFIG = HERE / "device_run.json"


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


class Server(ThreadingHTTPServer):
    def server_bind(self):
        self.socket.bind(self.server_address)
        self.server_name = "localhost"
        self.server_port = self.server_address[1]


def main():
    global CONFIG, SERVE_ROOT
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=SERVE_ROOT,
                        help="Isolated directory containing per-graph model folders")
    parser.add_argument("--config", type=Path, default=CONFIG,
                        help="Run configuration containing run name and graph list")
    args = parser.parse_args()
    SERVE_ROOT = args.root.resolve()
    CONFIG = args.config.resolve()
    print("Fine GPU server 127.0.0.1:8714; models ->", SERVE_ROOT,
          "; uploads ->", RESULTS, flush=True)
    Server(("127.0.0.1", 8714), Handler).serve_forever()


if __name__ == "__main__":
    main()
