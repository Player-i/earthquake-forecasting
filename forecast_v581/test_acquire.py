import io
from pathlib import Path

import pytest

from forecast_v579 import acquire as prior
from . import acquire as a


class FakeProcess:
    def __init__(self, data, *, exitcode=0, stderr=b""):
        self.stdout, self.stderr = io.BytesIO(data), io.BytesIO(stderr)
        self.exitcode = exitcode
        self.killed = False
        self.waited = False

    def poll(self):
        return self.exitcode if self.waited else None

    def wait(self, timeout=None):
        self.waited = True
        return self.exitcode

    def kill(self):
        self.killed = True


def raw(status, headers, body=b""):
    lines = [f"HTTP/2 {status}"] + [f"{k}: {v}" for k, v in headers]
    return ("\r\n".join(lines) + "\r\n\r\n").encode() + body


def test_tail_literal_suffix_and_exact_range():
    tail = b"x" * prior.TAIL_SIZE
    start = prior.ARCHIVE_SIZE-prior.TAIL_SIZE
    end = prior.ARCHIVE_SIZE-1
    response = raw(206, [("content-range", f"bytes {start}-{end}/{prior.ARCHIVE_SIZE}"),
                         ("content-length", str(prior.TAIL_SIZE))], tail)
    calls, processes = [], []
    def factory(command, **kwargs):
        calls.append(command)
        p = FakeProcess(response)
        processes.append(p)
        return p
    source = a.CurlSource(process_factory=factory)
    assert source.read(start, end) == tail
    argv = calls[0]
    assert argv[argv.index("--range")+1] == "-65536"
    assert argv[argv.index("--max-filesize")+1] == str(prior.TAIL_SIZE)
    assert "--no-location" in argv and argv[1] == "--disable"
    assert processes[0].waited and not processes[0].killed


def test_exact_positive_payload_range():
    start, end = prior.PAYLOAD_START, prior.PAYLOAD_START+1
    calls = []
    def factory(command, **kwargs):
        calls.append(command)
        return FakeProcess(raw(206, [("content-range", f"bytes {start}-{end}/{prior.ARCHIVE_SIZE}")], b"ab"))
    source = a.CurlSource(process_factory=factory)
    assert source.read(start,end) == b"ab"
    assert calls[0][calls[0].index("--range")+1] == f"{start}-{end}"


def test_head_exact_identity_and_exit_code():
    response = raw(200, [("Content-Length", str(prior.ARCHIVE_SIZE)), ("ETag", prior.ARCHIVE_ETAG),
                         ("Last-Modified", prior.LAST_MODIFIED)])
    calls = []
    def factory(command, **kwargs):
        calls.append(command)
        return FakeProcess(response)
    a.CurlSource(process_factory=factory).head()
    assert "--head" in calls[0] and "--include" not in calls[0]
    with pytest.raises(prior.AcquisitionError, match="curl exit 28"):
        a.CurlSource(process_factory=lambda *args, **kwargs: FakeProcess(response, exitcode=28,
                                                                       stderr=b"timed out")).head()


@pytest.mark.parametrize("case", ["200", "range", "etag", "duplicate", "gzip", "redirect"])
def test_refusal_kills_process_without_body_read(case):
    headers = [("Content-Range", f"bytes 0-1/{prior.ARCHIVE_SIZE}")]
    status = 206
    if case == "200": status = 200
    elif case == "range": headers[0] = ("Content-Range", "bytes 1-2/3")
    elif case == "etag": headers += [("ETag", '"changed"')]
    elif case == "duplicate": headers += [("Content-Range", "conflicting")]
    elif case == "gzip": headers += [("Content-Encoding", "gzip")]
    else: status = 302
    p = FakeProcess(raw(status, headers, b"ab"))
    source = a.CurlSource(process_factory=lambda *args, **kwargs:p)
    with pytest.raises(prior.AcquisitionError):
        source.read(0,1)
    assert p.killed and source.bytes_read == 0


def test_curl_nonzero_after_complete_range_fails():
    p = FakeProcess(raw(206, [("Content-Range", f"bytes 0-1/{prior.ARCHIVE_SIZE}")], b"ab"), exitcode=28,
                    stderr=b"operation timed out")
    source = a.CurlSource(process_factory=lambda *args,**kwargs:p)
    with pytest.raises(prior.AcquisitionError, match="curl exit 28"):
        source.read(0,1)
    assert source.bytes_read == 2
