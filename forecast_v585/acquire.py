"""V5.85 source-only parallel range checkpoints and full ZIP verification."""
import concurrent.futures
import hashlib
import json
import os
import shutil
import tempfile
import time
from pathlib import Path

from forecast_v579 import acquire as pinned
from forecast_v581.acquire import CurlSource

CHUNK_SIZE = 8 * 1024**2
WORKERS = 4
SECONDS = 720
RESERVE = 60
CACHE = Path("/tmp/csep-v585-cache")
MANIFEST = "checkpoint.json"
OUTPUT = "ETAS_DROneDayMd2.95_1day.hdf5"
require = pinned.require


def ranges(start=pinned.PAYLOAD_START, size=pinned.MEMBER.compressed_size, step=CHUNK_SIZE):
    require(size > 0 and step > 0, "invalid layout")
    return [(a, min(a+step, start+size)-1) for a in range(start, start+size, step)]


def identity():
    return {"url": pinned.URL, "archive_size": pinned.ARCHIVE_SIZE,
            "etag": pinned.ARCHIVE_ETAG, "last_modified": pinned.LAST_MODIFIED,
            "member": pinned.MEMBER.name, "local_header_sha256": pinned.HEADER_SHA256,
            "tail_sha256": pinned.TAIL_SHA256, "payload_start": pinned.PAYLOAD_START,
            "compressed_size": pinned.MEMBER.compressed_size, "chunk_size": CHUNK_SIZE}


def digest_file(path):
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def fname(i):
    return f"chunk-{i:04d}.bin"


def external(cache):
    require(cache == cache.resolve(), "symlink/noncanonical cache path")
    root = Path(__file__).resolve().parents[1]
    require(root != cache and root not in cache.parents
            and all(not (p/".git").exists() for p in (cache, *cache.parents)),
            "cache must be external and without Git ancestry")
    cache.mkdir(mode=0o700, exist_ok=True)
    require(cache.is_dir(), "cache is not directory")


def load_checkpoint(cache, layout):
    path = cache/MANIFEST
    if not path.exists():
        require(not any(cache.glob("chunk-*.bin")), "orphaned checkpoint chunks")
        return {}
    require(path.is_file() and not path.is_symlink(), "unsafe checkpoint manifest")
    doc = json.loads(path.read_text())
    require(doc["identity"] == identity(), "checkpoint identity mismatch")
    entries = doc["chunks"]
    require(isinstance(entries, dict), "invalid checkpoint chunks")
    checked = {}
    for key, row in entries.items():
        i = int(key)
        require(key == str(i) and 0 <= i < len(layout), "checkpoint index mismatch")
        a, b = layout[i]
        f = cache/fname(i)
        require(row["start"] == a and row["end"] == b and f.is_file() and
                not f.is_symlink() and f.stat().st_size == b-a+1 and
                digest_file(f) == row["sha256"], "checkpoint bytes/hash mismatch")
        checked[i] = row
    require({p.name for p in cache.glob("chunk-*.bin")} == {fname(i) for i in checked},
            "unexpected checkpoint chunks")
    return checked


def write_checkpoint(cache, chunks):
    # Manifest is last; an interrupted commit may leave orphans and fail closed.
    fd, name = tempfile.mkstemp(dir=cache, prefix=".manifest-")
    with os.fdopen(fd, "w") as f:
        json.dump({"identity": identity(), "chunks": {str(i):v for i,v in sorted(chunks.items())}},
                  f, indent=2, sort_keys=True)
        f.flush()
        os.fsync(f.fileno())
    os.replace(name, cache/MANIFEST)


def retrieve(i, layout, staged, deadline):
    a, b = layout[i]
    source = CurlSource(seconds=max(0, deadline-time.monotonic()), byte_limit=b-a+2)
    row = {"start": a, "end": b}
    try:
        data = source.read(a, b)
        require(len(data) == b-a+1, "incorrect chunk length")
        path = staged/fname(i)
        path.write_bytes(data)
        row["sha256"] = hashlib.sha256(data).hexdigest()
        return i, row, None, source.requests, source.bytes_read
    except Exception as err:
        return i, row, f"{type(err).__name__}: {err}", source.requests, source.bytes_read


class ChunkSource:
    """Sequential local replay for original extraction; no network or parser."""
    def __init__(self, cache, layout, chunks):
        self.cache, self.layout, self.chunks = cache, layout, chunks

    def stream(self, start, end):
        # The original extractor asks for 64 MiB ranges, comprising 8 chunks.
        offset = start
        for i, (a,b) in enumerate(self.layout):
            if b < start or a > end:
                continue
            require(a == offset and b <= end, "noncontiguous chunk replay")
            data = (self.cache/fname(i)).read_bytes()
            require(len(data) == b-a+1 and pinned.sha256(data) == self.chunks[i]["sha256"],
                    "chunk changed before replay")
            yield data
            offset = b+1
        require(offset == end+1, "incomplete chunk replay")


def main():
    before = time.monotonic()
    stop = before+SECONDS
    layout = ranges()
    status = {"stage":"external_cache","source":pinned.URL,"member":pinned.MEMBER.name,
              "assessment_score":None,"total_chunks":len(layout),"chunk_size":CHUNK_SIZE,
              "ok":False,"http_requests":0,"response_body_bytes":0,"errors":[]}
    chunks = {}
    try:
        external(CACHE)
        chunks = load_checkpoint(CACHE, layout)
        require(not (CACHE/OUTPUT).exists(), "verified output already exists; no overwrite")
        pending = [i for i in range(len(layout)) if i not in chunks]
        missing = sum(layout[i][1]-layout[i][0]+1 for i in pending)
        require(shutil.disk_usage(CACHE).free >= missing+pinned.MEMBER.size,
                "insufficient external disk capacity")
        status["resume_chunks"] = len(chunks)
        status["stage"] = "pre_transfer_metadata"
        meta = CurlSource(seconds=max(0,stop-RESERVE-time.monotonic()))
        try:
            pinned.acquire(None,meta,metadata_only=True)
        finally:
            status["http_requests"] += meta.requests
            status["response_body_bytes"] += meta.bytes_read
        status["stage"] = "member_transfer"
        with tempfile.TemporaryDirectory(dir=CACHE,prefix=".staged-") as td:
            staged = Path(td)
            good = {}
            with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
                for j in range(0,len(pending),WORKERS):
                    if time.monotonic() >= stop-RESERVE:
                        status["errors"].append("transfer deadline reached before next batch")
                        break
                    batch = pending[j:j+WORKERS]
                    outcomes = pool.map(lambda i: retrieve(i,layout,staged,stop-RESERVE), batch)
                    failed = False
                    for i,row,err,req,n in outcomes:
                        status["http_requests"] += req
                        status["response_body_bytes"] += n
                        if err:
                            status["errors"].append({"chunk":i,"error":err})
                            failed = True
                        else:
                            good[i] = row
                    if failed:
                        break
            status["stage"] = "post_transfer_head"
            meta = CurlSource(seconds=max(0,stop-time.monotonic()))
            try:
                meta.head()
            finally:
                status["http_requests"] += meta.requests
                status["response_body_bytes"] += meta.bytes_read
            for i in good:
                os.replace(staged/fname(i),CACHE/fname(i))
            chunks.update(good)
            write_checkpoint(CACHE,chunks)
        status["stage"] = "checkpointed"
        if len(chunks) != len(layout):
            raise pinned.AcquisitionError("incomplete member; resume only exact authenticated chunks")
        status["stage"] = "full_member_verification"
        require(time.monotonic() < stop,"verification deadline expired")
        path = None
        try:
            with tempfile.NamedTemporaryFile(dir=CACHE, prefix=".raw-", delete=False) as f:
                path = Path(f.name)
                result = pinned.extract(ChunkSource(CACHE,layout,chunks),pinned.MEMBER,pinned.PAYLOAD_START,f)
            require(time.monotonic() < stop,"verification deadline expired")
            os.link(path,CACHE/OUTPUT)
            status.update(result)
        finally:
            if path is not None:
                path.unlink(missing_ok=True)
        status["stage"] = "verified_member"
        status["ok"] = True
    except Exception as exc:
        status["error_type"],status["error"] = type(exc).__name__,str(exc)
    finally:
        status["verified_chunks"] = len(chunks)
        status["verified_compressed_bytes"] = sum(row["end"]-row["start"]+1 for row in chunks.values())
        status["checkpoint"] = chunks
        status["elapsed_seconds"] = round(time.monotonic()-before,3)
        print(json.dumps(status,indent=2,sort_keys=True))
    return 0 if status["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
