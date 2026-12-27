"""Blind robust station-score normalization on the V5.5 panel. See DETECTION.md."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import maximum_filter1d

from forecast_v53.archive import WEIGHTS, check_weights, panel
from forecast_v53.experiment import LEVELS, SAMPLES, batches, design, prepare
from forecast_v55.weak import BUDGET, SHIFTS, VALID, _groups


RULES = ("relative", "gated", "slide", "hard")


def scan(p, threshold):
    """Use only the three station series, independently for every recording."""
    p = np.asarray(p, dtype=float)
    if (p.ndim != 3 or p.shape[1:] != (3, VALID) or not 0 < threshold < 1
            or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any()):
        raise ValueError("Expected three valid station probability series per window")
    x = np.log(np.maximum(p, 1e-8))
    center = np.median(x, axis=-1, keepdims=True)
    mad = np.median(np.abs(x-center), axis=-1, keepdims=True)
    scale = np.maximum(np.log(2.), 1.4826*mad)
    peaks = maximum_filter1d(p, size=501, axis=-1, mode="nearest")
    excess = (np.log(np.maximum(peaks, 1e-8)) - center) / scale
    a = np.arcsinh(np.maximum(0., excess))

    def pool(values):
        return np.sort(values, axis=1)[:, :2].sum(axis=1).max(axis=-1)

    slide = np.stack([np.roll(a[:, i], offset, axis=-1)
                      for i, offset in enumerate(SHIFTS)], axis=1)
    return dict(relative=pool(a), gated=pool(a * (peaks > threshold)),
                slide=pool(slide), hard=np.median(peaks, axis=1).max(axis=-1))


def detector(data):
    """Repeat the frozen V5.5 preprocessing, including per-record normalization."""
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
        if windows.ndim != 4 or windows.shape != (3, windows.shape[1], 3, SAMPLES):
            raise ValueError("Invalid waveform dimensions")
        x = torch.as_tensor(windows.reshape(-1, 3, SAMPLES), dtype=torch.float32)
        p = model(model.annotate_batch_pre(x, {}))[:, col, left:-right].numpy()
        return scan(p.reshape(3, -1, VALID).transpose(1, 0, 2), threshold)

    return predict


def collect(data):
    predict = detector(data)
    for event, trials in design(panel()):
        print(event["name"], flush=True)
        sites, scale, _ = prepare(data, event)
        post = (windows for meta, _, windows in batches(sites, scale, trials)
                if meta["background"] == "post")
        for i, (trial, windows) in enumerate(zip(trials, post, strict=True)):
            scores = predict(windows)
            for j, level in enumerate(LEVELS):
                yield dict(event=event["event"], split=event["split"], window=i,
                           bin_start=trial[0], level=level,
                           **{rule: scores[rule][j] for rule in RULES})


def summarize(ledger):
    """Freeze each threshold on unique calibration shams and pair test records."""
    keys = ["event", "split", "window", "bin_start", "level"]
    expected = [(e["event"], e["split"], i, trial[0], level)
                for e, trials in design(panel()) for i, trial in enumerate(trials)
                for level in LEVELS]
    if sorted(ledger[keys].itertuples(index=False, name=None)) != sorted(expected):
        raise ValueError("Expected one complete paired panel")
    if (not np.isfinite(ledger[list(RULES)].to_numpy()).all()
            or (ledger.gated > ledger.relative).any()):
        raise ValueError("Invalid score or increased gated score")

    shams = ledger[ledger.level == 0]
    train = shams[shams.split == "calibration"]
    test = shams[shams.split == "test"].set_index(["event", "window"])
    injected = ledger[(ledger.split == "test") & (ledger.level > 0)]
    pairs = injected.join(test[list(RULES)], on=["event", "window"], rsuffix="_sham",
                          validate="many_to_one")
    operating, summary = [], []
    for rule in RULES:
        cutoff = np.sort(train[rule])[-BUDGET-1]
        info = dict(rule=rule, cutoff=cutoff)
        for split, table in [("calibration", train), ("test", test)]:
            info[split+"_n"] = len(table)
            info[split+"_alerts"] = (table[rule] > cutoff).sum()
            info[split+"_ties"] = (table[rule] == cutoff).sum()
            info[split+"_rate"] = (table[rule] > cutoff).mean()
        operating.append(info)
        for group, label, rows in _groups(pairs):
            score, sham = rows[rule], rows[rule+"_sham"]
            alert, base = score > cutoff, sham > cutoff
            new, lost = alert & ~base, ~alert & base
            # At the same relative cutoff, did the subthreshold candidates
            # actually make the difference between a new alert and silence?
            needed = int((new & (rows.gated <= cutoff)).sum()) if rule == "relative" else None
            summary.append(dict(group=group, label=label, rule=rule,
                                windows=rows[["event", "window"]].drop_duplicates().shape[0],
                                probes=len(rows), new=new.sum(), lost=lost.sum(),
                                sham_rate=base.mean(), alert_rate=alert.mean(),
                                net=(new.sum()-lost.sum()) / len(rows),
                                paired_win=(score > sham).mean() + .5*(score == sham).mean(),
                                new_requiring_weak=needed))
    return pd.DataFrame(operating), pd.DataFrame(summary).astype({"new_requiring_weak": "Int64"})


def run(data, output):
    output.mkdir(parents=True, exist_ok=False)
    ledger = pd.DataFrame(collect(data))
    operating, summary = summarize(ledger)
    ledger.to_csv(output / "ledger.csv", index=False)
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
