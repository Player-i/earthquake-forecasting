"""Blind multi-station scans of V5.3 post-event windows. See WEAK.md."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import maximum_filter1d

from forecast_v53.archive import WEIGHTS, check_weights, panel
from forecast_v53.experiment import LEVELS, SAMPLES, batches, design, prepare


RULES = ("hard", "soft", "censored", "slide")
SHIFTS = (0, 833, -833)
BUDGET = 16
VALID = 2501


def scan(p, threshold):
    """One P series per station and window. No trial information enters here."""
    p = np.asarray(p, dtype=float)
    if (p.ndim != 3 or p.shape[1:] != (3, VALID) or not 0 < threshold < 1
            or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any()):
        raise ValueError("Expected three valid station probability series per window")
    peaks = maximum_filter1d(p, size=501, axis=-1, mode="nearest")
    hard = np.median(peaks, axis=1).max(axis=-1)

    def pool(values):
        product = np.prod(values / (values + threshold), axis=1)
        return np.cbrt(product.max(axis=-1))

    shifted = np.stack([np.roll(peaks[:, i], offset, axis=-1)
                        for i, offset in enumerate(SHIFTS)], axis=1)
    return dict(hard=hard, soft=pool(peaks), censored=pool(np.maximum(peaks, threshold)),
                slide=pool(shifted))


def detector(data):
    """Load only when replaying. Inference and normalization are per recording."""
    import torch
    from seisbench.models import PhaseNet

    torch.set_num_threads(2)
    for filename in WEIGHTS:
        check_weights(data / filename)
    cfg = json.loads((data / "instance.json.v2").read_text())
    model = PhaseNet(**cfg["model_args"])
    model.load_state_dict(torch.load(data / "instance.pt.v2", map_location="cpu", weights_only=True))
    model.eval()
    col = model.labels.index("P")
    left, right = cfg["default_args"]["blinding"]
    threshold = cfg["default_args"]["P_threshold"]

    @torch.inference_mode()
    def predict(windows):
        # Axes: station, independent window, component, sample.
        if windows.shape != (3, windows.shape[1], 3, SAMPLES):
            raise ValueError("Invalid waveform dimensions")
        x = torch.as_tensor(windows.reshape(-1, 3, SAMPLES), dtype=torch.float32)
        p = model(model.annotate_batch_pre(x, {}))[:, col, left:-right].numpy()
        return scan(p.reshape(3, -1, VALID).transpose(1, 0, 2), threshold)

    return predict


def collect(data):
    predict = detector(data)
    for e, trials in design(panel()):
        print(e["name"], flush=True)
        sites, scale, _ = prepare(data, e)
        post = (windows for meta, _, windows in batches(sites, scale, trials)
                if meta["background"] == "post")
        for i, (trial, windows) in enumerate(zip(trials, post, strict=True)):
            values = predict(windows)
            for j, level in enumerate(LEVELS):
                yield dict(event=e["event"], split=e["split"], window=i, bin_start=trial[0],
                           level=level, **{name: values[name][j] for name in RULES})


def _groups(x):
    weak = x[x.level <= 2]
    yield "weak", "all", weak
    for level, part in x.groupby("level"):
        yield "strength", f"{level:g}", part
    for start, part in weak.groupby("bin_start"):
        yield "weak_bin", str(start), part
    for event, part in weak.groupby("event"):
        yield "weak_event", event, part
        yield "weak_omit", event, weak[weak.event != event]


def summarize(ledger):
    """Freeze calibration cutoffs, then report test alerts and a ranking check."""
    keys = ["event", "split", "window", "bin_start", "level"]
    expected = [(e["event"], e["split"], i, trial[0], level)
                for e, trials in design(panel()) for i, trial in enumerate(trials)
                for level in LEVELS]
    if sorted(ledger[keys].itertuples(index=False, name=None)) != sorted(expected):
        raise ValueError("Expected one complete paired panel")
    if not np.isfinite(ledger[list(RULES)].to_numpy()).all():
        raise ValueError("Nonfinite score")
    calibration = ledger[(ledger.split == "calibration") & (ledger.level == 0)]
    test = ledger[ledger.split == "test"]
    shams = test[test.level == 0].set_index(["event", "window"])
    positive = test[test.level > 0]
    operating, summary = [], []
    for rule in RULES:
        source = calibration[rule].to_numpy()
        cutoff = np.sort(source)[-BUDGET-1]
        sham = shams[rule].to_numpy()
        operating.append(dict(rule=rule, cutoff=cutoff, calibration_n=len(source),
                              calibration_alerts=(source > cutoff).sum(),
                              calibration_ties=(source == cutoff).sum(), test_n=len(sham),
                              test_alerts=(sham > cutoff).sum(), test_ties=(sham == cutoff).sum(),
                              calibration_rate=(source > cutoff).mean(),
                              test_rate=(sham > cutoff).mean()))
        difficult = np.sort(sham)[-BUDGET:]
        scores = positive[rule].to_numpy()[:, None]
        rank = ((scores > difficult) + .5*(scores == difficult)).mean(axis=1)
        pairs = positive.join(shams[rule].rename("paired"), on=["event", "window"],
                              validate="many_to_one").assign(rank_score=rank)
        for group, label, rows in _groups(pairs):
            base, alert = rows.paired > cutoff, rows[rule] > cutoff
            new, lost = (alert & ~base).sum(), (~alert & base).sum()
            summary.append(dict(group=group, label=label, rule=rule,
                                windows=rows[["event", "window"]].drop_duplicates().shape[0],
                                probes=len(rows), new=new, lost=lost, sham_rate=base.mean(),
                                alert_rate=alert.mean(), net=(new-lost)/len(rows),
                                rank_score=rows.rank_score.mean()))
    return pd.DataFrame(operating), pd.DataFrame(summary)


def run(data, output):
    output.mkdir(parents=True, exist_ok=False)
    ledger = pd.DataFrame(collect(data))
    operating, summary = summarize(ledger)
    ledger.to_csv(output / "ledger.csv.gz", index=False, compression=dict(method="gzip", mtime=0))
    operating.to_csv(output / "thresholds.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    print(operating.to_string(index=False))
    print(summary[summary.group == "weak"].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.data, args.output)
