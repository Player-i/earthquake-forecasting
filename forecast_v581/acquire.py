"""V5.81 transport-only successor to V5.79; no HDF5 parsing or scoring."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import signal
import subprocess
import time
from email.message import Message

from forecast_v579 import acquire as previous


class CurlResponse:
    """Read curl's HTTP headers before exposing any body through the file API."""
    def __init__(self, process, url):
        self.process = process
        self.url = url
        self.headers = Message()
        self.finished = False
        try:
            header_budget = 64 * 1024
            status_line = process.stdout.readline(header_budget+1)
            header_budget -= len(status_line)
            parts = status_line.decode("ascii").strip().split(maxsplit=2)
            previous.require(header_budget >= 0 and len(parts) >= 2 and
                             parts[0].startswith("HTTP/"), "invalid curl HTTP status line")
            self.status = int(parts[1])
            while True:
                line = process.stdout.readline(header_budget+1)
                header_budget -= len(line)
                previous.require(header_budget >= 0 and line, "invalid/oversized curl header")
                if line in (b"\r\n", b"\n"):
                    break
                key, sep, value = line.decode("iso-8859-1").partition(":")
                previous.require(bool(sep) and key.strip() == key, "invalid curl response header")
                key, value = key.lower(), value.strip()
                if key in ("content-length", "content-range", "content-encoding", "etag", "last-modified"):
                    existing = self.headers.get_all(key, [])
                    previous.require(not existing or existing == [value], "conflicting HTTP headers")
                if key not in self.headers:
                    self.headers[key] = value
                elif key not in ("content-length", "content-range", "content-encoding", "etag", "last-modified"):
                    self.headers[key] = value
        except BaseException:
            self.close()
            raise

    def geturl(self):
        return self.url

    def read(self, size=-1):
        data = self.process.stdout.read(size)
        if len(data) == 0 or (size >= 0 and len(data) < size):
            code = self.process.wait(timeout=5)
            self.finished = True
            error = self.process.stderr.read(2048).decode("utf-8", errors="replace").strip()
            previous.require(code == 0, f"curl exit {code}: {error}")
        return data

    def close(self):
        if self.process.poll() is None:
            self.process.kill()
            self.process.wait(timeout=5)
        self.process.stdout.close()
        self.process.stderr.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, exc_tb):
        self.close()
        return False


class CurlSource(previous.Source):
    def __init__(self, *, process_factory=subprocess.Popen, **kwargs):
        super().__init__(**kwargs)
        self.process_factory = process_factory

    def _open(self, method, headers=None):
        remaining = self.deadline-time.monotonic()
        previous.require(remaining > 0, "time budget exhausted")
        previous.require(self.url == previous.URL, "unapproved source URL")
        command = ["curl", "--disable", "--silent", "--show-error", "--suppress-connect-headers",
                   "--no-location", "--proto", "=https", "--connect-timeout", str(min(10, remaining)),
                   "--max-time", str(min(45, remaining)), "--user-agent", previous.USER_AGENT]
        if method == "HEAD":
            command += ["--head"]
        else:
            previous.require(method == "GET" and headers and headers.get("Range", "").startswith("bytes="),
                             "missing explicit range")
            interval = headers["Range"][6:]
            start, end = map(int, interval.split("-"))
            if (start, end) == (previous.ARCHIVE_SIZE-previous.TAIL_SIZE, previous.ARCHIVE_SIZE-1):
                interval = f"-{previous.TAIL_SIZE}"
            command += ["--include", "--range", interval, "--max-filesize", str(end-start+1)]
        command.append(self.url)
        self.requests += 1
        process = self.process_factory(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        response = CurlResponse(process, self.url)
        try:
            previous.require(response.headers.get("Content-Encoding", "identity") == "identity",
                             "unexpected HTTP content encoding")
            return response
        except BaseException:
            response.close()
            raise

    def head(self):
        with self._open("HEAD") as f:
            previous.require(f.status == 200 and f.headers.get("Content-Length") == str(self.size)
                             and f.headers.get("ETag") == self.etag
                             and f.headers.get("Last-Modified") == self.last_modified,
                             "HEAD archive identity mismatch")
            previous.require(not f.read(1), "unexpected HEAD body")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--metadata-only", action="store_true")
    args = parser.parse_args()
    if not args.metadata_only and args.output is None:
        parser.error("--output is required outside metadata-only mode")
    source, status = CurlSource(), {}
    before = time.monotonic()
    def expired(signum, frame):
        raise previous.AcquisitionError("hard wall-clock acquisition deadline exceeded")
    signal.signal(signal.SIGALRM, expired)
    signal.alarm(previous.LIMIT_SECONDS)
    ok = False
    try:
        previous.acquire(args.output, source, metadata_only=args.metadata_only, status=status)
        ok = True
    except Exception as e:
        status.update({"error_type": type(e).__name__, "error": str(e)})
    finally:
        signal.alarm(0)
        status.update({"ok": ok, "response_body_bytes": source.bytes_read,
                       "http_requests": source.requests, "elapsed_seconds": round(time.monotonic()-before,3),
                       "transport": "curl"})
        print(json.dumps(status, indent=2, sort_keys=True))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
