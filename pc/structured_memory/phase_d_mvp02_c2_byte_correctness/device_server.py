#!/usr/bin/env python3
"""Loopback-through-HDC fixture transfer and correctness JSON collection."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys
from urllib.parse import parse_qs, unquote, urlparse

ROOT = Path(__file__).resolve().parent
ASSETS = (ROOT / ".assets").resolve()
UPLOAD = ROOT / "results/local/device"


class Handler(BaseHTTPRequestHandler):
    def send_bytes(self, data: bytes, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Content-Type", "application/octet-stream")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/suite.json":
            self.send_bytes((ROOT / ".build/suite.json").read_bytes())
            return
        if parsed.path == "/health":
            self.send_bytes(b"OK")
            return
        if not parsed.path.startswith("/file/"):
            self.send_error(404)
            return
        relative = unquote(parsed.path[len("/file/"):])
        path = (ASSETS / relative).resolve()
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
        parsed = urlparse(self.path)
        if not parsed.path.startswith("/upload/"):
            self.send_error(404)
            return
        name = Path(unquote(parsed.path[len("/upload/"):])).name
        if not name:
            self.send_error(400)
            return
        length = int(self.headers.get("Content-Length", "0"))
        data = self.rfile.read(length)
        UPLOAD.mkdir(parents=True, exist_ok=True)
        (UPLOAD / name).write_bytes(data)
        print(f"upload {name} bytes={length}", flush=True)
        self.send_bytes(b"", 200)

    def log_message(self, fmt: str, *args) -> None:
        print(fmt % args, flush=True)


class Server(ThreadingHTTPServer):
    def server_bind(self) -> None:
        self.socket.bind(self.server_address)
        self.server_name = "localhost"
        self.server_port = self.server_address[1]


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8723
    print(f"MVP02C2 correctness transfer server port={port}", flush=True)
    Server(("0.0.0.0", port), Handler).serve_forever()
