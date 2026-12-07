#!/usr/bin/env python3
"""USB-reverse fixture transfer and same-run raw asset collection."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
from urllib.parse import parse_qs, unquote, urlsplit

ROOT = Path(__file__).resolve().parent
ASSETS = (ROOT / ".assets").resolve()
RESULTS = ROOT / "results/local"


class Handler(BaseHTTPRequestHandler):
    def send_bytes(self, data: bytes, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        parsed = urlsplit(self.path)
        if parsed.path == "/suites.json":
            self.send_bytes((ROOT / ".build/suites.json").read_bytes())
            return
        if parsed.path == "/health":
            self.send_bytes(b"OK")
            return
        parts = parsed.path.split("/")
        if len(parts) < 4 or parts[1] != "file":
            self.send_error(404)
            return
        suite = parts[2]
        relative = unquote("/".join(parts[3:]))
        path = (ASSETS / suite / relative).resolve()
        if ASSETS not in path.parents or not path.is_file():
            self.send_error(404)
            return
        query = parse_qs(parsed.query)
        offset = int(query.get("offset", ["0"])[0])
        size = int(query.get("size", [str(path.stat().st_size)])[0])
        with path.open("rb") as stream:
            stream.seek(offset)
            data = stream.read(size)
        if len(data) != size:
            self.send_error(416)
            return
        self.send_bytes(data)

    def do_PUT(self) -> None:
        parts = urlsplit(self.path).path.split("/")
        if len(parts) != 4 or parts[1] != "upload":
            self.send_error(404)
            return
        suite = parts[2]
        name = Path(unquote(parts[3])).name
        expected_suite = json.loads((ROOT / ".build/run.json").read_text(encoding="utf-8"))["suite"]
        if suite != expected_suite or not name:
            self.send_error(400)
            return
        length = int(self.headers.get("Content-Length", "0"))
        data = self.rfile.read(length)
        destination = RESULTS / suite
        destination.mkdir(parents=True, exist_ok=True)
        (destination / name).write_bytes(data)
        print(f"upload {suite}/{name} bytes={length}", flush=True)
        self.send_bytes(b"OK")

    def log_message(self, fmt: str, *args) -> None:
        print(fmt % args, flush=True)


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8724
    print(f"MVP03_A1 capture transfer server port={port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
