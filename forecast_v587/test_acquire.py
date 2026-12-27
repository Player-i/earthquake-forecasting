import hashlib
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch
from .acquire import validated_inventory


def synthetic_archive(tmp_path, names=("model.csv", "catalog.json")):
    file = tmp_path / "archive.zip"
    with zipfile.ZipFile(file, "w") as z:
        for name in names:
            z.writestr(name, b"synthetic test only")
    digest = hashlib.md5(file.read_bytes(), usedforsecurity=False).hexdigest()
    return file, digest


class GateTests(unittest.TestCase):
    def test_inventory_central_only(self):
        with tempfile.TemporaryDirectory() as d:
            f, md5 = synthetic_archive(Path(d))
            with patch.object(zipfile.ZipFile, "open", side_effect=AssertionError("member opened")):
                r = validated_inventory(f, md5, 1, 1_000_000)
            self.assertEqual(r["member_names"], ["model.csv", "catalog.json"])
            self.assertEqual(r["md5"], md5)

    def test_wrong_hash_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            f, md5 = synthetic_archive(Path(d))
            with self.assertRaisesRegex(ValueError, "MD5"):
                validated_inventory(f, "0" * 32, 1, 1_000_000)

    def test_unsafe_member_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            f, md5 = synthetic_archive(Path(d), ("../bad",))
            with self.assertRaisesRegex(ValueError, "unsafe"):
                validated_inventory(f, md5, 1, 1_000_000)


if __name__ == "__main__":
    unittest.main()
