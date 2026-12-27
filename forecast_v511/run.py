"""Reproduce the count-only contrasts from the audited weekly forecast ledger."""
import argparse
import json

import numpy as np
import pandas as pd

from challenge_issue import report as prior

ROOT = prior.ROOT
DEST = ROOT / "results/v5.11"
PIN = "25eaec47b6603f01ba7571a9e99ddcbc4178ffff32dd06deae274a43988d7c09"
KEYS = ("v510", "repeat")
BASELINES = {"fixed_095": .95, "unscaled": 1.}


def ablate(rows):
    """For each week all models below use identical time and cell probabilities."""
    w = rows.copy()
    n = w.events.to_numpy()
    reward = w.regional_reward + w.log_multiplier
    raw = w.v510_exposure / w.v510_scale
    variance = w.v510_mc_var / w.v510_scale**2
    if not ((raw > 0) & (variance >= 0) & (w.controls > 1)).all():
        raise ValueError("Invalid assessment integral")
    for k in KEYS:
        a = w[k+"_scale"]
        np.testing.assert_allclose(w[k+"_exposure"]/a, raw, rtol=0, atol=1e-9)
        np.testing.assert_allclose(w[k+"_mc_var"]/a**2, variance, rtol=0, atol=1e-10)
        np.testing.assert_allclose(reward+n*np.log(a)-a*raw, w[k], rtol=0, atol=1e-9)
    for ref, scale in BASELINES.items():
        w[ref] = reward+n*np.log(scale)-scale*raw
        w[ref+"_exposure"] = scale*raw
        for k in KEYS:
            s = w[k+"_scale"]
            delta = n*np.log(s/scale) - (s-scale)*raw
            np.testing.assert_allclose(w[k]-w[ref], delta, rtol=0, atol=1e-9)
            w[k+"_vs_"+ref] = delta
    w["raw_mc_var"] = variance
    return w


def summarize(w, group):
    """Use shared draws, selecting a single ETAS competitor over each sample."""
    fields = ["events", *KEYS, *BASELINES, *prior.RIVALS]
    groups = w.groupby(group, sort=True)[fields].sum().to_numpy()
    if len(groups) < 2:
        raise ValueError("Too few paired groups")
    total = groups.sum(axis=0)
    best = prior.RIVALS[int(total[5:].argmax())]
    idx = np.random.default_rng(1).integers(len(groups), size=(2000, len(groups)))
    draws = groups[idx].sum(axis=1)
    deleted = total-groups
    result = []
    for k in KEYS:
        for ref in (*BASELINES, "best_of_eight"):
            def contrast(x):
                ll = x[..., fields.index(k)]
                rival = x[..., fields.index(ref)] if ref in BASELINES else x[..., 5:].max(axis=-1)
                return ll-rival

            def gain(x):
                if (x[..., 0] <= 0).any():
                    raise ValueError("No reports")
                return np.exp(contrast(x)/x[..., 0])

            if ref in BASELINES:
                exposure = w[ref+"_exposure"].sum()
                var = (w[k+"_scale"]-BASELINES[ref])**2*w.raw_mc_var
            else:
                arm = best.removesuffix("_online")
                exposure = (w[arm+"_exposure"]*(w[arm+"_scale"] if arm != best else 1.)).sum()
                var = w[k+"_mc_var"]
            low, high = np.percentile(gain(draws), [2.5, 97.5])
            omit = gain(deleted)
            result.append(dict(model=k, reference=ref, selected=best if ref not in BASELINES else ref,
                               events=int(total[0]), expected=w[k+"_exposure"].sum(),
                               reference_expected=exposure, delta_nats=contrast(total), gain=gain(total),
                               low=low, high=high, leave_min=omit.min(), leave_max=omit.max(),
                               paired_mc_se_nats_per_event=np.sqrt(var.sum())/total[0]))
    return pd.DataFrame(result)


def run():
    if prior.digest(prior.DEFAULT/"manifest.json") != PIN:
        raise ValueError("Historical issue experiment changed")
    prior.report()
    w = ablate(prior.read(prior.DEFAULT/"weeks.csv"))
    result = summarize(w, w.issue.str[:7])
    out = w[["issue", "events", "unscaled_exposure", "fixed_095_exposure", *BASELINES,
             *[k+"_vs_"+ref for k in KEYS for ref in BASELINES]]]
    return {"ablation.csv": out, "summary.csv": result}


def verify(write=False):
    tables = run()
    for path, table in tables.items():
        if write:
            DEST.mkdir(exist_ok=True, parents=True)
            table.to_csv(DEST/path, index=False, mode="x")
        else:
            pd.testing.assert_frame_equal(table, prior.read(DEST/path), rtol=1e-10, atol=1e-10)
    sources = ["forecast_v511/PROTOCOL.md", "forecast_v511/run.py",
               "results/challenge_issue/manifest.json"]
    meta = dict(sources={p: prior.digest(ROOT/p) for p in sources},
                outputs={p: prior.digest(DEST/p) for p in tables})
    path = DEST/"manifest.json"
    if write:
        with path.open("x") as f:
            json.dump(meta, f, sort_keys=True, indent=2)
            f.write("\n")
    elif json.loads(path.read_text()) != meta:
        raise ValueError("Digest mismatch")
    return tables["summary.csv"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    print(verify(parser.parse_args().write).to_string(index=False))
