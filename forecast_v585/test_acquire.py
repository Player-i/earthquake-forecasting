import tempfile
import unittest
import zlib
from pathlib import Path
from unittest.mock import patch
from forecast_v585 import acquire as a

class Tests(unittest.TestCase):
    def test_layout(self):
        r=a.ranges()
        self.assertEqual(r[0][0],a.pinned.PAYLOAD_START)
        self.assertTrue(all(b+1==c for (_,b),(c,_) in zip(r,r[1:])))
        self.assertEqual(sum(b-x+1 for x,b in r),a.pinned.MEMBER.compressed_size)
        self.assertLessEqual(max(b-x+1 for x,b in r),8*1024**2)
    def test_checkpoint_replay_and_tampering(self):
        with tempfile.TemporaryDirectory() as td:
            cache=Path(td)
            layout=a.ranges(100,7,3)
            chunks={}
            for i,(s,e) in enumerate(layout):
                f=cache/a.fname(i)
                f.write_bytes(b"abcdefg"[s-100:e-99])
                chunks[i]={"start":s,"end":e,"sha256":a.digest_file(f)}
            a.write_checkpoint(cache,chunks)
            self.assertEqual(a.load_checkpoint(cache,layout),chunks)
            self.assertEqual(b"".join(a.ChunkSource(cache,layout,chunks).stream(100,106)),b"abcdefg")
            (cache/a.fname(1)).write_bytes(b"BAD")
            with self.assertRaises(a.pinned.AcquisitionError):
                a.load_checkpoint(cache,layout)
            with self.assertRaises(a.pinned.AcquisitionError):
                list(a.ChunkSource(cache,layout,chunks).stream(100,106))
    def test_orphan(self):
        with tempfile.TemporaryDirectory() as td:
            cache=Path(td); (cache/a.fname(0)).write_bytes(b"x")
            with self.assertRaises(a.pinned.AcquisitionError):
                a.load_checkpoint(cache,[(0,0)])
    def test_original_extract_on_chunk_stream(self):
        import io
        data=b"synthetic payload"*1000
        comp=zlib.compressobj(wbits=-15)
        raw=comp.compress(data)+comp.flush()
        m=a.pinned.Member("test",0,len(raw),len(data),zlib.crc32(data),8,0)
        with tempfile.TemporaryDirectory() as td:
            cache=Path(td);layout=a.ranges(0,len(raw),8);chunks={}
            for i,(s,e) in enumerate(layout):
                f=cache/a.fname(i);f.write_bytes(raw[s:e+1]);chunks[i]={"start":s,"end":e,"sha256":a.digest_file(f)}
            sink=io.BytesIO()
            with patch.object(a.pinned,"RANGE_CHUNK",16):
                result=a.pinned.extract(a.ChunkSource(cache,layout,chunks),m,0,sink)
            self.assertEqual(sink.getvalue(),data)
            self.assertEqual(result["hdf5_sha256"],a.pinned.sha256(data))

if __name__=="__main__":
    unittest.main()
