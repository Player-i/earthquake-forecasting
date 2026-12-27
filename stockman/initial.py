"""Run the initial matched comparison before opening the validation search."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .model import Panel, Tree, start
from .panel import PAIRS, OUT


def digest(file):
    return sha256(Path(file).read_bytes()).hexdigest()


def run():
    scores = []
    for target, cut in PAIRS:
        fit = Panel("refit", target, cut, extended=False)
        official = Panel("official", target, cut, extended=False)
        tree = Tree().fit(fit)
        g = start(tree, official.x)
        n = official.n
        ref = np.log(official.cell).sum()-official.mass.sum()
        joint = np.log(official.cell*g[:n]).sum()-official.weights @ g
        np.testing.assert_allclose(joint-ref, n*official.gain(g), rtol=1e-10)
        scores.append(dict(target=target, cut=cut/10, n=n, q=official.q,
                           etas=ref/n, initial=joint/n, gain=np.exp((joint-ref)/n)))
        print("Initial pair completed", target, cut/10, "reports", n, flush=True)
    file = OUT/"initial.csv"
    pd.DataFrame(scores).to_csv(file, index=False)
    root = OUT.parents[1]
    inputs = [file, *sorted((OUT/"fits").glob("*.json"))]
    inputs.extend(root/"stockman"/name for name in
                  ("PROTOCOL.md", "catalog.py", "panel.py", "model.py", "fit.py", "extra.py", "initial.py"))
    (OUT/"initial_hashes.json").write_text(json.dumps(
        {str(f.relative_to(root)): digest(f) for f in inputs}, indent=2)+"\n")


if __name__ == "__main__":
    run()
