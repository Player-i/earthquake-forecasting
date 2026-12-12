"""Replay the paired temporal comparisons without any raw catalogs."""
import json

import numpy as np

from forecast_v55 import panel, verify
from . import run


def check(folder, pairs=run.PAIRS, extra=()):
    """Reconcile calendars, counts, scale identities and all reported intervals."""
    meta = json.loads((folder / "manifest.json").read_text())
    if set(meta["outputs"]) != verify.OUTPUTS | set(extra):
        raise ValueError("Incomplete output set")
    panel.check_sources()
    if not run.sources().items() <= meta["sources"].items():
        raise ValueError("Source drift")
    verify._hashes(panel.ROOT, meta["sources"])
    verify._hashes(folder, meta["outputs"])
    expected = json.loads((panel.ARCHIVE / "manifest.json").read_text())
    releases = run.extension.archive._manifest("releases.csv")
    annual = {r["issue"][:4]: r["revision_sha256"] for r in releases if r["issue"] >= "2020"}
    if meta["inputs"] != dict(benchmark=expected["inputs"], annual=annual):
        raise ValueError("Unmatched input metadata")
    if set(meta["tasks"]) != set(run.TASKS):
        raise ValueError("Expected all three thresholds")
    tables = {k: verify._read(folder / f"{k}.csv")
              for k in ("blocks", "summary", "diagnostics", "effects")}
    if any(set(t.dataset) != set(run.TASKS) for t in tables.values()):
        raise ValueError("Incomplete task coverage")
    for name, info in meta["tasks"].items():
        if (info["train_end"] != "2014-01-01 00:00:00" or info["start"] != 14244.
                or info["end"] != 16436. or not 0 <= info["replay_max_abs_block_nats"] < 1.e-7):
            raise ValueError("Unexpected window or failed parent replay")
        b, s, d, e = (t[t.dataset == name] for t in tables.values())
        edges = np.r_[np.arange(14244., 16436., 30.), 16436.]
        np.testing.assert_array_equal(b.start, edges[:-1])
        np.testing.assert_array_equal(b.end, edges[1:])
        if len(d) != 1 or d.events.iloc[0] != b.events.sum() or (b.events < 0).any():
            raise ValueError("Invalid report counts")
        arms = set(b) - {"dataset", "start", "end", "events", "adaptive", "v54"}
        verify._effects(b, e, arms)
        for k, charge in zip(e.model, e.count_charge):
            np.testing.assert_allclose(d[k] - d.v54, charge, rtol=1.e-10, atol=1.e-8)
        np.testing.assert_allclose(d.down, .95*d.v54)
        np.testing.assert_allclose((b.down-b.v54).sum(),
                                   b.events.sum()*np.log(.95)+.05*d.v54.iloc[0], atol=1.e-8)
        if "combined" in b:
            np.testing.assert_allclose(d.v58, .95*d.combined)
        se = {(r.model, r.reference): r.mc_se_nats for r in s.itertuples()}
        if len(s) != len(pairs) or set(se) != set(pairs) or (s.mc_se_nats < 0).any():
            raise ValueError("Incomplete paired scores")
        verify._compare(s, verify.summarize(b, se))
    return tables


if __name__ == "__main__":
    t = check(panel.ROOT / "results/v5.9/benchmark")
    print(len(t["blocks"]), "blocks and", len(t["summary"]), "paired scores verified")
