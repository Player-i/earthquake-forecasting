"""Post hoc signal-level and template-noise checks on the four test sequences."""
import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from forecast_v53.archive import FS, panel, station_data
from forecast_v53.experiment import PRE, SAMPLES, design, make_probe, prepare
from forecast_v53.pickers import masks, neural_picker, trigger_picker


def noise_probes(data, event):
    # Cut at the same sites with the same time offsets, but 15 seconds
    # before the reference P. The segment ends 3.6 seconds before that P.
    origin = datetime.fromisoformat(event["template"]["time"]).replace(tzinfo=None)
    for station, meta in event["sites"].items():
        raw, zero = station_data(data, event, station)["tpl"]
        lag = round((datetime.fromisoformat(meta["pick"]) - origin).total_seconds()*FS)
        yield make_probe(raw, zero + lag - 15*FS)


def check(data):
    detectors = {"phase": neural_picker(data), "trigger": trigger_picker}
    fields = ["sham", "noise_at_16", "signal_001", "signal_01", "signal_1", "noise_at_1"]
    rows = []
    for e, trials in design(panel()):
        if e["split"] != "test":
            continue
        sites, scale, _ = prepare(data, e)
        noise = list(noise_probes(data, e))
        print(e["name"], flush=True)
        for start, delay, lead in trials:
            for role in ("post", "control"):
                batch, truth = [], []
                for (waves, probe, lag, _), null in zip(sites, noise):
                    trace, zero = waves[role]
                    i = zero + delay - lead
                    p = lead + lag
                    clip = trace[:, i:i+SAMPLES]
                    copy = np.repeat(clip[None], len(fields), axis=0)
                    add = np.stack([null*16/scale, probe*.01, probe*.1, probe, null])
                    copy[1:, :, p-PRE:p-PRE+probe.shape[1]] += add
                    batch.extend(copy)
                    truth.append(p)
                for name, pick in detectors.items():
                    bits = masks(pick(np.asarray(batch)), truth, len(fields))
                    row = dict(event=e["event"], background=role, detector=name,
                               bin_start=start, delay_samples=delay)
                    for k, code in enumerate(bits):
                        votes = int(code) if k == 0 else int(code) & ~int(bits[0])
                        row[fields[k]] = int(votes.bit_count() >= 2)
                    rows.append(row)
    cols = ["event", "detector", "background", "bin_start"]
    df = pd.DataFrame(rows)
    df["n"] = 1
    return df.groupby(cols, as_index=False)[["n", *fields]].sum()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")
    table = check(args.data)
    table.to_csv(args.output, mode="x", index=False)
    print(table[table.bin_start < 60].groupby(["detector", "background"]).sum(numeric_only=True).to_string())
