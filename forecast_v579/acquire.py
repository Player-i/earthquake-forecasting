"""Bounded, source-only extraction of a pinned original CSEP ZIP member."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import struct
import tempfile
import time
import urllib.parse
import urllib.request
import zlib
from dataclasses import dataclass


URL = "https://zenodo.org/records/15076187/files/Next_day_CSEP_database.zip"
USER_AGENT = "Research dataset metadata audit/1.0"
LIMIT_BYTES = 1_000_000_000
LIMIT_SECONDS = 360
RANGE_CHUNK = 64 * 1024**2
READ_CHUNK = 1024**2
OUTPUT_CHUNK = 4 * 1024**2
TAIL_SIZE = 65_536


@dataclass(frozen=True)
class Member:
    name: str
    offset: int
    compressed_size: int
    size: int
    crc32: int
    method: int
    flags: int


MEMBER = Member("hdf5_files/ETAS_DROneDayMd2.95_1day.hdf5", 10_353_149_207,
                939_066_478, 975_242_565, 0x05A9B223, 8, 8)
ARCHIVE_SIZE = 56_449_171_382
ARCHIVE_ETAG = '"md5:a29fba14b7b2ad3f8f7900ca5e5255d2"'
LAST_MODIFIED = "Tue, 15 Sep 2026 02:55:01 GMT"
TAIL_SHA256 = "ec4be95ff3e14bdf20105343f866388cd9940b01141fa4191e0ce137b0b58e11"
HEADER_SHA256 = "fe57af8a9037386ae65851a3b09da6f56a50cb9a58fe43a52ed50784403ff445"
HEADER_SIZE = 102
PAYLOAD_START = 10_353_149_309


class AcquisitionError(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise AcquisitionError(message)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def parse_directory(tail, archive_size):
    """Read only a central directory wholly contained within a bounded tail."""
    base = archive_size - len(tail)
    eocd = tail.rfind(b"PK\x05\x06")
    require(eocd >= 0 and eocd + 22 <= len(tail), "missing EOCD")
    _, disk, cddisk, count1, count, size, offset, comment = struct.unpack_from(
        "<4s4H2LH", tail, eocd)
    require(eocd + 22 + comment == len(tail) and disk == cddisk == 0,
            "invalid or multi-disk EOCD")
    if count == 0xffff or size == 0xffffffff or offset == 0xffffffff:
        locator = eocd - 20
        require(locator >= 0, "missing ZIP64 locator")
        mark, zipdisk, zipoff, disks = struct.unpack_from("<4sLQL", tail, locator)
        require(mark == b"PK\x06\x07" and zipdisk == 0 and disks == 1,
                "invalid ZIP64 locator")
        pos = zipoff - base
        require(0 <= pos <= locator - 56, "ZIP64 record outside bounded tail")
        mark, recsize, _, _, disk, cddisk, count1, count, size, offset = struct.unpack_from(
            "<4sQ2H2L4Q", tail, pos)
        require(mark == b"PK\x06\x06" and pos + 12 + recsize == locator and
                disk == cddisk == 0, "invalid ZIP64 EOCD")
    require(count1 == count and count <= 1024, "bad directory count")
    pos, stop = offset - base, offset - base + size
    require(0 <= pos <= stop <= eocd, "central directory outside bounded tail")
    members = {}
    for _ in range(count):
        require(pos + 46 <= stop, "truncated central directory")
        item = struct.unpack_from("<4s6H3L5H2L", tail, pos)
        mark, _, _, flags, method, _, _, crc, compressed, size, nlen, xlen, clen, disk, _, _, local = item
        require(mark == b"PK\x01\x02" and disk == 0, "bad member directory entry")
        end = pos + 46 + nlen + xlen + clen
        require(end <= stop, "truncated member name/extra")
        name = tail[pos+46:pos+46+nlen].decode("utf-8" if flags & 0x800 else "cp437")
        extra = tail[pos+46+nlen:pos+46+nlen+xlen]
        j = 0
        while j < len(extra):
            require(j + 4 <= len(extra), "truncated extra header")
            tag, n = struct.unpack_from("<HH", extra, j)
            j += 4
            require(j + n <= len(extra), "truncated extra field")
            if tag == 1:
                q = j
                vals = []
                for value in (size, compressed, local):
                    if value == 0xffffffff:
                        require(q + 8 <= j+n, "truncated ZIP64 extra")
                        value = struct.unpack_from("<Q", extra, q)[0]
                        q += 8
                    vals.append(value)
                size, compressed, local = vals
            j += n
        require(name not in members, "duplicate member name")
        require(local < offset and compressed < archive_size and size < 100_000_000_000,
                "invalid member bounds")
        members[name] = Member(name, local, compressed, size, crc, method, flags)
        pos = end
    require(pos == stop, "central directory size mismatch")
    return members, (offset, stop - (offset - base))


def parse_local_header(header, member):
    require(len(header) >= 30, "truncated local header")
    mark, _, flags, method, _, _, crc, csize, size, nlen, xlen = struct.unpack_from(
        "<4s5H3L2H", header)
    require(mark == b"PK\x03\x04" and flags == member.flags and method == member.method,
            "local header conflicts with central directory")
    require(flags & 1 == 0 and method == 8, "encrypted/non-DEFLATE member")
    require(len(header) == 30+nlen+xlen, "local header length mismatch")
    name = header[30:30+nlen].decode("utf-8" if flags & 0x800 else "cp437")
    require(name == member.name, "local name mismatch")
    # Data descriptor (bit 3) permits zero local CRC/sizes; central values govern.
    if not flags & 8:
        require(crc == member.crc32 and csize in (member.compressed_size, 0xffffffff)
                and size in (member.size, 0xffffffff), "local size/CRC conflict")
    return member.offset + len(header)


class Source:
    def __init__(self, *, url=URL, size=ARCHIVE_SIZE, etag=ARCHIVE_ETAG,
                 last_modified=LAST_MODIFIED, byte_limit=LIMIT_BYTES, seconds=LIMIT_SECONDS,
                 opener=urllib.request.urlopen):
        self.url, self.size, self.etag, self.last_modified = url, size, etag, last_modified
        self.limit, self.deadline = byte_limit, time.monotonic()+seconds
        self.bytes_read, self.requests = 0, 0
        self.opener = opener

    def _open(self, method, headers=None):
        remaining = self.deadline-time.monotonic()
        require(remaining > 0, "time budget exhausted")
        request = urllib.request.Request(self.url, method=method,
            headers={"User-Agent": USER_AGENT, "Accept-Encoding": "identity", **(headers or {})})
        self.requests += 1
        result = self.opener(request, timeout=min(20, remaining))
        try:
            expected = urllib.parse.urlsplit(self.url)
            actual = urllib.parse.urlsplit(result.geturl())
            require((actual.scheme, actual.netloc) == (expected.scheme, expected.netloc),
                    "redirect outside approved source origin")
            require(result.headers.get("Content-Encoding", "identity") == "identity",
                    "unexpected HTTP content encoding")
        except BaseException:
            result.close()
            raise
        return result

    def head(self):
        with self._open("HEAD") as f:
            require(f.status == 200 and f.headers.get("Content-Length") == str(self.size)
                    and f.headers.get("ETag") == self.etag
                    and f.headers.get("Last-Modified") == self.last_modified,
                    "HEAD archive identity mismatch")

    def stream(self, start, end):
        size = end-start+1
        require(0 <= start <= end < self.size and self.bytes_read+size <= self.limit,
                "range/byte budget exceeded")
        with self._open("GET", {"Range": f"bytes={start}-{end}"}) as f:
            require(f.status == 206, f"HTTP range refusal: {f.status}")
            require(f.headers.get("Content-Range") == f"bytes {start}-{end}/{self.size}",
                    "Content-Range mismatch")
            require(f.headers.get("Content-Length") in (None, str(size)),
                    "Content-Length mismatch")
            require(f.headers.get("ETag") in (None, self.etag), "range ETag mismatch")
            remaining = size
            while remaining:
                require(time.monotonic() < self.deadline, "time budget exhausted")
                block = f.read(min(READ_CHUNK, remaining))
                self.bytes_read += len(block)
                remaining -= len(block)
                require(block and remaining >= 0, "short or oversized range body")
                yield block
            require(time.monotonic() < self.deadline, "time budget exhausted")
            # Request at most one surplus byte; count it against the hard cap.
            if self.bytes_read < self.limit:
                extra = f.read(1)
                self.bytes_read += len(extra)
                require(not extra, "range body extends beyond declared interval")

    def read(self, start, end):
        return b"".join(self.stream(start, end))


def extract(source, member, start, sink):
    """Stream compressed member bytes through raw DEFLATE; no HDF5 parsing."""
    d = zlib.decompressobj(-15)
    raw_hash, comp_hash = hashlib.sha256(), hashlib.sha256()
    raw_size, comp_size, crc = 0, 0, 0
    for offset in range(start, start+member.compressed_size, RANGE_CHUNK):
        end = min(offset+RANGE_CHUNK, start+member.compressed_size)-1
        for block in source.stream(offset, end):
            comp_hash.update(block)
            comp_size += len(block)
            while block:
                require(not d.eof, "trailing compressed bytes")
                out = d.decompress(block, min(OUTPUT_CHUNK, member.size-raw_size+1))
                block = d.unconsumed_tail
                require(not d.unused_data, "trailing data in DEFLATE stream")
                raw_size += len(out)
                require(raw_size <= member.size, "decompressed-size limit exceeded")
                crc = zlib.crc32(out, crc)
                raw_hash.update(out)
                sink.write(out)
    require(d.eof and comp_size == member.compressed_size and raw_size == member.size,
            "DEFLATE stream or size mismatch")
    require(crc == member.crc32, "archive member CRC32 mismatch")
    return {"compressed_sha256": comp_hash.hexdigest(), "hdf5_sha256": raw_hash.hexdigest(),
            "compressed_bytes": comp_size, "hdf5_bytes": raw_size, "crc32": f"{crc:08x}"}


def acquire(output, source, *, metadata_only=False, status=None):
    if status is None:
        status = {}
    status.update({"stage": "head_before", "source": URL, "member": MEMBER.name,
                   "assessment_score": None})
    source.head()
    status["stage"] = "central_directory"
    tail = source.read(ARCHIVE_SIZE-TAIL_SIZE, ARCHIVE_SIZE-1)
    require(sha256(tail) == TAIL_SHA256, "archive tail SHA256 mismatch")
    members, directory = parse_directory(tail, ARCHIVE_SIZE)
    require(len(members) == 64 and directory == (56_449_164_131, 7153), "directory identity mismatch")
    require(members.get(MEMBER.name) == MEMBER, "selected member identity mismatch")
    status["stage"] = "local_header"
    header = source.read(MEMBER.offset, MEMBER.offset+HEADER_SIZE-1)
    require(sha256(header) == HEADER_SHA256, "local header SHA256 mismatch")
    start = parse_local_header(header, MEMBER)
    require(start == PAYLOAD_START, "member payload offset mismatch")
    status.update({"tail_sha256": TAIL_SHA256, "header_sha256": HEADER_SHA256,
                   "payload_range": [start, start+MEMBER.compressed_size-1]})
    if metadata_only:
        status["stage"] = "head_after"
        source.head()
        status["stage"] = "metadata_verified"
        return status
    require(output is not None, "missing external output path")
    output = Path(output).resolve()
    root = Path(__file__).resolve().parent.parent
    require(root not in output.parents and all(not (p/".git").exists() for p in output.parents),
            "output must be outside research checkout")
    require(output.parent.is_dir() and not output.exists(), "output parent missing or output exists")
    partial = None
    try:
        status["stage"] = "member_transfer"
        with tempfile.NamedTemporaryFile(dir=output.parent, prefix=".csep-partial-", delete=False) as sink:
            partial = Path(sink.name)
            result = extract(source, MEMBER, start, sink)
        status["stage"] = "head_after"
        source.head()
        status["stage"] = "finalize"
        # Atomic create that cannot replace an existing output.
        os.link(partial, output)
        status.update(result)
        status["stage"] = "member_verified"
        return status
    finally:
        if partial is not None:
            partial.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--metadata-only", action="store_true")
    args = parser.parse_args()
    if not args.metadata_only and args.output is None:
        parser.error("--output is required outside metadata-only mode")
    source, status = Source(), {}
    before = time.monotonic()
    # Hard wall-clock deadline (including blocked reads) on the research Linux host.
    def expired(signum, frame):
        raise AcquisitionError("hard wall-clock acquisition deadline exceeded")
    signal.signal(signal.SIGALRM, expired)
    signal.alarm(LIMIT_SECONDS)
    ok = False
    try:
        acquire(args.output, source, metadata_only=args.metadata_only, status=status)
        ok = True
    except Exception as e:
        status.update({"error_type": type(e).__name__, "error": str(e)})
    finally:
        signal.alarm(0)
        status.update({"ok": ok, "response_body_bytes": source.bytes_read,
                       "http_requests": source.requests, "elapsed_seconds": round(time.monotonic()-before,3)})
        print(json.dumps(status, indent=2, sort_keys=True))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
