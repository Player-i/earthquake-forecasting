import hashlib
import io
import struct
import zipfile
import zlib
from dataclasses import replace

import pytest

from . import acquire as a


class Reply(io.BytesIO):
    def __init__(self, body, status, headers, url):
        super().__init__(body)
        self.status = status
        self.headers = headers
        self.url = url
        self.read_calls = 0

    def geturl(self):
        return self.url

    def read(self, *args):
        self.read_calls += 1
        return super().read(*args)


class FakeHTTP:
    def __init__(self, data, alter=None):
        self.data = data
        self.alter = alter
        self.calls, self.replies = [], []
        self.url = "https://example.test/archive.zip"
        self.etag = '"pin"'
        self.last_modified = "pinned date"

    def opener(self, request, timeout):
        method = request.get_method()
        self.calls.append((method, request.get_header("Range")))
        if method == "HEAD":
            reply = Reply(b"", 200, {"Content-Length": str(len(self.data)), "ETag": self.etag,
                          "Last-Modified": self.last_modified}, self.url)
        else:
            start, end = map(int, request.get_header("Range")[6:].split("-"))
            block = self.data[start:end+1]
            reply = Reply(block, 206, {"Content-Range": f"bytes {start}-{end}/{len(self.data)}",
                                      "Content-Length": str(len(block))}, self.url)
        if self.alter:
            self.alter(method, reply)
        self.replies.append(reply)
        return reply

    def source(self, **kwargs):
        return a.Source(url=self.url, size=len(self.data), etag=self.etag, last_modified=self.last_modified,
                        opener=self.opener, **kwargs)


def make_zip(monkeypatch, *, zip64=False):
    if zip64:
        monkeypatch.setattr(zipfile, "ZIP64_LIMIT", 8)
    payload = b"synthetic-only-abcde" * 20000
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("decoy.dat", b"decoy")
        z.writestr("hdf5_files/synthetic.hdf5", payload)
    return output.getvalue(), payload


@pytest.mark.parametrize("zip64", [False, True])
def test_exact_member_extraction(monkeypatch, zip64):
    data, payload = make_zip(monkeypatch, zip64=zip64)
    fake = FakeHTTP(data)
    source = fake.source()
    source.head()
    directory, (offset, size) = a.parse_directory(source.read(0, len(data)-1), len(data))
    assert len(directory) == 2
    assert data[offset:offset+4] == b"PK\x01\x02"
    assert size > 0
    member = directory["hdf5_files/synthetic.hdf5"]
    prefix = source.read(member.offset, member.offset+29)
    nlen, xlen = struct.unpack_from("<HH", prefix, 26)
    header = source.read(member.offset, member.offset+30+nlen+xlen-1)
    start = a.parse_local_header(header, member)
    monkeypatch.setattr(a, "RANGE_CHUNK", 23)
    monkeypatch.setattr(a, "READ_CHUNK", 7)
    monkeypatch.setattr(a, "OUTPUT_CHUNK", 1111)
    output = io.BytesIO()
    result = a.extract(source, member, start, output)
    assert output.getvalue() == payload
    assert result["hdf5_sha256"] == hashlib.sha256(payload).hexdigest()
    assert result["compressed_sha256"] == hashlib.sha256(data[start:start+member.compressed_size]).hexdigest()
    assert result["crc32"] == f"{zlib.crc32(payload):08x}"
    assert result["compressed_bytes"] == member.compressed_size
    assert result["hdf5_bytes"] == len(payload)
    source.head()
    assert fake.calls[-1] == ("HEAD", None)


@pytest.mark.parametrize("kind", ["status", "range", "length", "etag", "encoding", "redirect"])
def test_range_fails_before_payload_read(kind):
    def alter(method, reply):
        if method != "GET":
            return
        if kind == "status":
            reply.status = 200
        elif kind == "range":
            reply.headers["Content-Range"] = "bytes 1-2/100"
        elif kind == "length":
            reply.headers["Content-Length"] = "100"
        elif kind == "etag":
            reply.headers["ETag"] = '"changed"'
        elif kind == "encoding":
            reply.headers["Content-Encoding"] = "gzip"
        else:
            reply.url = "https://unapproved.test/x"
    fake = FakeHTTP(b"abc", alter=alter)
    source = fake.source()
    with pytest.raises(a.AcquisitionError):
        source.read(0, 1)
    assert source.bytes_read == 0
    assert fake.replies[0].read_calls == 0


def test_byte_budget_before_request():
    fake = FakeHTTP(b"abc")
    source = fake.source(byte_limit=1)
    with pytest.raises(a.AcquisitionError, match="budget"):
        source.read(0, 1)
    assert not fake.calls


def test_head_identity_failure():
    def alter(method, reply):
        reply.headers["Last-Modified"] = "changed"
    with pytest.raises(a.AcquisitionError, match="identity"):
        FakeHTTP(b"abc", alter=alter).source().head()


def test_truncated_body_and_surplus_body_fail():
    def truncate(method, reply):
        reply.seek(-1, 2)
        reply.truncate()
        reply.seek(0)
    def extend(method, reply):
        reply.seek(0, 2)
        reply.write(b"extra")
        reply.seek(0)
    for alter in [truncate, extend]:
        source = FakeHTTP(b"abc", alter=alter).source()
        with pytest.raises(a.AcquisitionError):
            source.read(0, 1)


def test_crc_bomb_and_name_mismatch(monkeypatch):
    data, payload = make_zip(monkeypatch)
    members, _ = a.parse_directory(data, len(data))
    member = members["hdf5_files/synthetic.hdf5"]
    nlen, xlen = struct.unpack_from("<HH", data, member.offset+26)
    header = data[member.offset:member.offset+30+nlen+xlen]
    start = a.parse_local_header(header, member)
    for mutated in [replace(member, crc32=1), replace(member, size=20)]:
        with pytest.raises(a.AcquisitionError):
            a.extract(FakeHTTP(data).source(), mutated, start, io.BytesIO())
    with pytest.raises(a.AcquisitionError, match="name mismatch"):
        a.parse_local_header(header, replace(member, name="wrong"))
