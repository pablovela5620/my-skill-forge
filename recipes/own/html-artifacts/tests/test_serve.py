"""Tests for scripts/serve.py, the local fallback server: full GET, Range (206 and 416), MIME types, first stdout line.

Run against the installed package (rattler-build test) or the recipe tree:
    SERVE_PY=<skill-dir>/scripts/serve.py pytest tests/test_serve.py
"""

import os
import subprocess
import sys
import urllib.error
import urllib.request
from collections.abc import Iterator
from email.message import Message
from pathlib import Path

import pytest

SERVE_PY = Path(os.environ.get("SERVE_PY", Path(__file__).resolve().parents[1] / "scripts" / "serve.py"))
BODY = bytes(range(256)) * 4  # 1024 known bytes


@pytest.fixture(scope="module")
def site(tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    """Serve a folder with one file per checked suffix; yield the base URL the server prints."""
    root = tmp_path_factory.mktemp("site")
    for name in ("page.html", "clip.mp4", "clip.webm", "viewer.wasm", "run.rrd"):
        (root / name).write_bytes(BODY)
    proc = subprocess.Popen([sys.executable, "-I", str(SERVE_PY), str(root)], stdout=subprocess.PIPE, text=True)
    try:
        assert proc.stdout is not None
        url = proc.stdout.readline().strip()
        assert url.startswith("http://127.0.0.1:") and url.endswith("/"), url
        yield url
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def _get(url: str, headers: dict[str, str] | None = None) -> tuple[int, Message, bytes]:
    """GET ``url``; return the status, the case-insensitive response headers and the body, also for 4xx."""
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers or {})) as r:
            return r.status, r.headers, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers, e.read()


def test_full_get_returns_the_whole_file_and_advertises_ranges(site: str) -> None:
    status, headers, body = _get(site + "clip.mp4")
    assert status == 200
    assert body == BODY
    assert headers["Accept-Ranges"] == "bytes"
    assert headers["Content-Length"] == "1024"


@pytest.mark.parametrize(
    ("header", "first", "last"),
    [("bytes=0-99", 0, 99), ("bytes=1000-", 1000, 1023), ("bytes=-24", 1000, 1023), ("bytes=1000-5000", 1000, 1023)],
)
def test_range_returns_206_with_exactly_those_bytes(site: str, header: str, first: int, last: int) -> None:
    status, headers, body = _get(site + "clip.mp4", {"Range": header})
    assert status == 206
    assert body == BODY[first : last + 1]
    assert headers["Content-Range"] == f"bytes {first}-{last}/1024"
    assert headers["Content-Length"] == str(last - first + 1)


@pytest.mark.parametrize("header", ["bytes=1024-", "bytes=2000-3000", "bytes=50-10"])
def test_unsatisfiable_range_returns_416(site: str, header: str) -> None:
    status, headers, _ = _get(site + "clip.mp4", {"Range": header})
    assert status == 416
    assert headers["Content-Range"] == "bytes */1024"


@pytest.mark.parametrize(
    ("name", "mime"),
    [
        ("page.html", "text/html"),
        ("clip.mp4", "video/mp4"),
        ("clip.webm", "video/webm"),
        ("viewer.wasm", "application/wasm"),
        ("run.rrd", "application/octet-stream"),
    ],
)
def test_mime_types(site: str, name: str, mime: str) -> None:
    _, headers, _ = _get(site + name)
    assert headers["Content-Type"].split(";")[0] == mime
