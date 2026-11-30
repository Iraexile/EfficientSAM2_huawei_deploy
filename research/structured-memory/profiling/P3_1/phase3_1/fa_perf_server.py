"""P3.1 USB-reverse server and between-round thermal collector."""
from pathlib import Path
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from urllib.parse import urlparse, unquote
import datetime, json, subprocess

HERE = Path(__file__).resolve().parent
SERVE_ROOT = HERE.parent / "phase3/device_models"
RESULTS = HERE / "device_results"
CONFIG = HERE / "device_run.json"
HDC = r"D:\DevEco Studio\sdk\default\openharmony\toolchains\hdc.exe"
RESULTS.mkdir(parents=True, exist_ok=True)


def thermal(label):
    outdir = RESULTS / "thermal"; outdir.mkdir(parents=True, exist_ok=True)
    records = {"label": label, "pc_time": datetime.datetime.now().astimezone().isoformat(), "queries": {}}
    commands = {"thermal_service": ["shell", "hidumper", "-s", "ThermalService", "-a", "-h"],
                "battery_service": ["shell", "hidumper", "-s", "BatteryService", "-a", "-h"],
                "thermal_zones": ["shell", "for f in /sys/class/thermal/thermal_zone*/temp; do echo $f; cat $f; done"]}
    for name, args in commands.items():
        try:
            p = subprocess.run([HDC] + args, capture_output=True, text=True, timeout=20)
            records["queries"][name] = {"returncode": p.returncode, "stdout": p.stdout, "stderr": p.stderr}
        except Exception as e:
            records["queries"][name] = {"error": repr(e)}
    (outdir / (label + ".json")).write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    print("THERMAL", label, flush=True)


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs): super().__init__(*args, directory=str(SERVE_ROOT), **kwargs)
    def do_GET(self):
        if self.path == "/suite.json":
            config = json.loads(CONFIG.read_text(encoding="utf-8"))
            body = json.dumps(config["jobs"]).encode("utf-8")
            self.send_response(200); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body); return
        super().do_GET()
    def do_PUT(self):
        rel = unquote(urlparse(self.path).path).removeprefix("/upload/")
        if not self.path.startswith("/upload/") or ".." in Path(rel).parts or Path(rel).is_absolute(): self.send_error(400); return
        dst = RESULTS / rel; dst.parent.mkdir(parents=True, exist_ok=True); n = int(self.headers.get("Content-Length", "0"))
        if n > 256 * 1024 * 1024: self.send_error(413); return
        with dst.open("wb") as f:
            while n:
                chunk = self.rfile.read(min(n, 1 << 20))
                if not chunk: break
                f.write(chunk); n -= len(chunk)
        self.send_response(200 if n == 0 else 400); self.send_header("Content-Length", "0"); self.end_headers()
        print("SAVED", rel, flush=True)
        if rel.endswith("/ROUND_COMPLETE.txt"): thermal(rel.split("/")[-2])
        if rel.endswith("/SUITE_COMPLETE.txt"): thermal("suite_after")
    def log_message(self, fmt, *args):
        if self.command == "PUT" or args and str(args[1]) != "200": print(fmt % args, flush=True)


def main():
    thermal("suite_before")
    print("P3.1 server 127.0.0.1:8716", flush=True)
    ThreadingHTTPServer(("127.0.0.1", 8716), Handler).serve_forever()

if __name__ == "__main__": main()
