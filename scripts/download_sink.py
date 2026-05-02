"""Tiny HTTP sink — accepts POSTed blobs from Chrome JS, writes to disk.

Usage:
    python scripts/download_sink.py [dest_root]   # default: backend/data/_raw

Chrome JS:
    fetch('http://127.0.0.1:9999/save', {
        method: 'POST',
        headers: {'X-Name': 'nyscrf/october_2025.pdf'},
        body: pdfBlob,
    });

The X-Name header is treated as a relative path under dest_root. Parent
dirs are created. CORS headers allow cross-origin POSTs from any page.
"""
from __future__ import annotations

import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

DEST = Path(sys.argv[1] if len(sys.argv) > 1 else "backend/data/_raw").resolve()
DEST.mkdir(parents=True, exist_ok=True)
print(f"Sink writing to {DEST}", file=sys.stderr, flush=True)


class Handler(BaseHTTPRequestHandler):
    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "X-Name, Content-Type")

    def do_OPTIONS(self):
        self.send_response(200)
        self._cors()
        self.end_headers()

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length)
        name = self.headers.get("X-Name", "unnamed.bin")
        # Strip leading slashes / absolute paths for safety
        name = name.lstrip("/\\")
        target = DEST / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(body)
        self.send_response(200)
        self._cors()
        self.end_headers()
        self.wfile.write(b"OK")
        print(f"saved {name} ({length} bytes)", file=sys.stderr, flush=True)

    def log_message(self, *args):
        return  # silence default stdout logging


if __name__ == "__main__":
    HTTPServer(("127.0.0.1", 9999), Handler).serve_forever()
