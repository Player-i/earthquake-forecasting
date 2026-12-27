"""Run recorded assessment checks on disposable copies of the committed archive."""
from pathlib import Path
from tempfile import TemporaryDirectory
from hashlib import sha256
import json
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SEVEN = "339a3d6fe458f6d45d6b8ef67f70c8e7d0edc047"


def replay():
    subprocess.run([sys.executable, "tools/check_release.py", "--replay"], cwd=ROOT, check=True)
    with TemporaryDirectory() as directory:
        copy = Path(directory)
        subprocess.run(["git", "checkout-index", "--all", f"--prefix={copy}/"], cwd=ROOT, check=True)
        env = dict(os.environ, QUAKE_ROOT=directory, PYTHONDONTWRITEBYTECODE="1")

        def check(*paths):
            subprocess.run([sys.executable, "-m", "pytest", "-q", "-rs", "--tb=short",
                            "--closed-replay", *paths], cwd=copy, env=env, check=True)

        # V5 uses a later NPP implementation. Never rewrite saved locks to combine them.
        check("challenge_transfer")
        for name in ("requirements.txt", "forecast_v4/npp/npp.py"):
            original = subprocess.check_output(["git", "show", SEVEN + ":" + name], cwd=ROOT)
            (copy / name).write_bytes(original)
        for study in ("seven/dev", "oaf"):
            hashes = json.loads((copy / "results" / study / "lock.json").read_text())["hashes"]
            for name, expected in hashes.items():
                if sha256((copy / name).read_bytes()).hexdigest() != expected:
                    raise RuntimeError(f"Changed {study} input {name}")
        check("acquisition", "chron", "crossfield", "globalbench", "independent",
              "m4", "m4binary", "oaf", "stockman", "seven")
        for script in ("check", "sensitivity"):
            subprocess.run([sys.executable, f"results/cascade/evaluation/{script}.py"],
                           cwd=copy, env=env, check=True)


if __name__ == "__main__":
    replay()
