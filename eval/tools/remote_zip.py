"""Read members of a large zip file on a web server without downloading all of it (HTTP range requests).

Used for CalMS21's 28 GB video zip: only the chosen test videos are fetched (disk space on the owner's machine).
    python eval/tools/remote_zip.py list URL
    python eval/tools/remote_zip.py get URL MEMBER [MEMBER ...] --out DIR
"""
from __future__ import annotations

import argparse
import io
import shutil
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

UA = {"User-Agent": "Mozilla/5.0 (research data client)"}


class RemoteFile(io.RawIOBase):
    """A read-only, seekable file over HTTP range requests (redirects followed on every request,
    since some servers sign short-lived redirect URLs)."""

    def __init__(self, url: str):
        self.url = url
        self.pos = 0
        req = urllib.request.Request(url, headers={**UA, "Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=120) as r:
            rng = r.headers.get("Content-Range", "")
        self.size = int(rng.split("/")[-1])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        if whence == 0:
            self.pos = offset
        elif whence == 1:
            self.pos += offset
        else:
            self.pos = self.size + offset
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        for attempt in range(6):
            try:
                req = urllib.request.Request(
                    self.url, headers={**UA, "Range": f"bytes={self.pos}-{self.pos + n - 1}"})
                with urllib.request.urlopen(req, timeout=300) as r:
                    data = r.read()
                break
            except Exception:  # noqa: BLE001 - network hiccups: retry
                if attempt == 5:
                    raise
                time.sleep(5 * (attempt + 1))
        self.pos += len(data)
        return data

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


def open_zip(url: str) -> zipfile.ZipFile:
    raw = RemoteFile(url)
    return zipfile.ZipFile(io.BufferedReader(raw, buffer_size=8 * 1024 * 1024))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["list", "get"])
    p.add_argument("url")
    p.add_argument("members", nargs="*")
    p.add_argument("--out", type=Path, default=Path("."))
    a = p.parse_args(argv)
    z = open_zip(a.url)
    if a.cmd == "list":
        for info in z.infolist():
            print(f"{info.filename}\t{info.file_size}\t{info.compress_size}")
        return
    a.out.mkdir(parents=True, exist_ok=True)
    for m in a.members:
        target = a.out / Path(m).name
        if target.exists() and target.stat().st_size == z.getinfo(m).file_size:
            print("have", target)
            continue
        tmp = target.with_suffix(target.suffix + ".part")
        with z.open(m) as src, open(tmp, "wb") as dst:
            shutil.copyfileobj(src, dst, 16 * 1024 * 1024)
        tmp.replace(target)
        print("got", target, target.stat().st_size)
        sys.stdout.flush()


if __name__ == "__main__":
    main()
