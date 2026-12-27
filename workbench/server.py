"""Serve the dashboard and versioned run snapshots with Python's standard library."""

import argparse
import gzip
import json
import re
import time
from os import fstat
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit

from training.experiments import RUNS_ROOT

from . import PROTOCOL_VERSION


STATIC = Path(__file__).resolve().parent / "static"
ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/scenes.js": ("scenes.js", "text/javascript; charset=utf-8"),
    "/charts.js": ("charts.js", "text/javascript; charset=utf-8"),
    "/icons.js": ("icons.js", "text/javascript; charset=utf-8"),
    "/signals.js": ("signals.js", "text/javascript; charset=utf-8"),
    "/demo.js": ("demo.js", "text/javascript; charset=utf-8"),
}
RUN_ENDPOINT = re.compile(r"/api/v1/runs/([a-zA-Z0-9_-]+)/(snapshot|resample)")


class WorkbenchServer(ThreadingHTTPServer):
    def __init__(self, address, root):
        super().__init__(address, Handler)
        self.root = root


class Handler(BaseHTTPRequestHandler):
    def log_request(self, code="-", size="-"):
        if str(code).startswith("5"):
            super().log_request(code, size)

    def send_body(self, data, content_type="application/json; charset=utf-8", etag=None):
        accepts = self.headers.get("Accept-Encoding", "")
        compressed = len(data) > 1024 and any(item.strip() == "gzip" for item in accepts.split(","))
        if compressed:
            data = gzip.compress(data, compresslevel=3)
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'")
        self.send_header("Vary", "Accept-Encoding")
        if compressed:
            self.send_header("Content-Encoding", "gzip")
        if etag:
            self.send_header("ETag", etag)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def list_runs(self):
        runs = []
        if not self.server.root.exists():
            return runs
        for path in self.server.root.glob("*/workbench/run.json"):
            try:
                data = json.loads(path.read_bytes())
                if (data.get("version") == PROTOCOL_VERSION
                        and data.get("id") == path.parent.parent.name):
                    runs.append(data)
            except (OSError, ValueError):
                continue
        return sorted(runs, key=lambda run: run["created_at"], reverse=True)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path in ASSETS:
            filename, content_type = ASSETS[path]
            return self.send_body((STATIC / filename).read_bytes(), content_type)
        if path == "/api/v1/runs":
            data = {"version": PROTOCOL_VERSION, "runs": self.list_runs()}
            return self.send_body(json.dumps(data, ensure_ascii=False).encode())
        match = RUN_ENDPOINT.fullmatch(path)
        if not match or match[2] != "snapshot":
            return self.send_error(HTTPStatus.NOT_FOUND)
        snapshot = self.server.root / match[1] / "workbench" / "snapshot.json"
        try:
            with snapshot.open("rb") as stream:
                stat = fstat(stream.fileno())
                etag = f'"{stat.st_mtime_ns:x}-{stat.st_size:x}"'
                if self.headers.get("If-None-Match") == etag:
                    self.send_response(HTTPStatus.NOT_MODIFIED)
                    self.send_header("ETag", etag)
                    self.end_headers()
                    return
                data = stream.read()
        except FileNotFoundError:
            return self.send_error(HTTPStatus.NOT_FOUND)
        return self.send_body(data, etag=etag)

    def do_POST(self):
        match = RUN_ENDPOINT.fullmatch(urlsplit(self.path).path)
        if not match or match[2] != "resample":
            return self.send_error(HTTPStatus.NOT_FOUND)
        if self.headers.get("X-Workbench") != "1":
            return self.send_error(HTTPStatus.FORBIDDEN)
        directory = self.server.root / match[1] / "workbench"
        try:
            frame = json.loads((directory / "snapshot.json").read_bytes())
            period = json.loads((directory / "run.json").read_bytes())["period"]
        except FileNotFoundError:
            return self.send_error(HTTPStatus.NOT_FOUND)
        if frame["status"] != "running" or time.time() - frame["captured_at"] > max(period * 4, 6):
            return self.send_error(HTTPStatus.CONFLICT)
        with NamedTemporaryFile(dir=directory, delete=False) as file:
            file.write(b"{}")
        Path(file.name).replace(directory / "resample.json")
        self.send_response(HTTPStatus.NO_CONTENT)
        self.end_headers()


def main():
    parser = argparse.ArgumentParser(description="Serve the vehicle simulation workbench")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--runs-dir", type=Path, default=RUNS_ROOT)
    args = parser.parse_args()
    with WorkbenchServer((args.host, args.port), args.runs_dir.resolve()) as server:
        print(f"Workbench: http://{args.host}:{server.server_port}/  ({server.root})", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
