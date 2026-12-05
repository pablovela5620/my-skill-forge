#!/usr/bin/env python3
"""Serve a folder on 127.0.0.1 with Range support, for HTML artifacts when there is no host.

Usage: python3 serve.py [DIR] [--port N]

DIR defaults to the current folder and --port to 0 (the OS picks a free port). The first stdout line is the base URL,
for example ``http://127.0.0.1:41733/``. A Range request gets 206 with Content-Range (Safari needs it to play video);
a range outside the file gets 416. Stop the server by its PID. Python 3.12+ standard library only (argparse, not tyro,
so it runs on any system Python).
"""

import argparse
import os
import re
import shutil
from functools import partial
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import BinaryIO

_RANGE: re.Pattern[str] = re.compile(r"bytes=(\d*)-(\d*)")


class _Limited:
    """A read-only view of the next ``left`` bytes of a file, for shutil.copyfileobj."""

    def __init__(self, f: BinaryIO, left: int) -> None:
        self.f: BinaryIO = f
        self.left: int = left

    def read(self, n: int = -1) -> bytes:
        data: bytes = self.f.read(self.left if n < 0 else min(n, self.left))
        self.left -= len(data)
        return data


class RangeHandler(SimpleHTTPRequestHandler):
    """SimpleHTTPRequestHandler with single-range ``Range: bytes=`` support and media MIME types."""

    extensions_map = {
        **SimpleHTTPRequestHandler.extensions_map,
        ".html": "text/html",
        ".mp4": "video/mp4",
        ".webm": "video/webm",
        ".wasm": "application/wasm",
        ".rrd": "application/octet-stream",
    }

    def send_head(self) -> BinaryIO | None:
        """Send 206 or 416 for a single byte range on a file; leave every other request to the base class."""
        self._range: tuple[int, int] | None = None
        match: re.Match[str] | None = _RANGE.fullmatch(self.headers.get("Range", "").strip())
        path: Path = Path(self.translate_path(self.path))
        if match is None or match.groups() == ("", "") or not path.is_file():
            return super().send_head()
        stat: os.stat_result = path.stat()
        size: int = stat.st_size
        first: str = match.group(1)
        last: str = match.group(2)
        if first:
            start: int = int(first)
            end: int = min(int(last), size - 1) if last else size - 1
        else:  # a suffix range: the last N bytes
            start, end = max(size - int(last), 0), size - 1
        if start >= size or start > end:
            self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
            self.send_header("Content-Range", f"bytes */{size}")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return None
        f: BinaryIO = path.open("rb")  # the base class closes it after copyfile
        f.seek(start)
        self._range = (start, end)
        self.send_response(HTTPStatus.PARTIAL_CONTENT)
        self.send_header("Content-Type", self.guess_type(path))
        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Last-Modified", self.date_time_string(int(stat.st_mtime)))
        self.end_headers()
        return f

    def end_headers(self) -> None:
        self.send_header("Accept-Ranges", "bytes")
        super().end_headers()

    def copyfile(self, source: BinaryIO, outputfile: BinaryIO) -> None:
        if self._range is None:
            super().copyfile(source, outputfile)
        else:
            shutil.copyfileobj(_Limited(source, self._range[1] - self._range[0] + 1), outputfile)


def main() -> None:
    parser: argparse.ArgumentParser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dir", nargs="?", default=".", type=Path, help="folder to serve (default: the current folder)")
    parser.add_argument("--port", type=int, default=0, help="port on 127.0.0.1 (default: 0, a free port)")
    args: argparse.Namespace = parser.parse_args()
    root: Path = args.dir.resolve()
    with ThreadingHTTPServer(("127.0.0.1", args.port), partial(RangeHandler, directory=str(root))) as httpd:
        print(f"http://127.0.0.1:{httpd.server_address[1]}/", flush=True)
        print(f"serving {root} as pid {os.getpid()}", flush=True)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
