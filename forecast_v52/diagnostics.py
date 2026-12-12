"""Exploratory paired score attribution on the same controls as the main run."""
import numpy as np
import pandas as pd

from .queries import resolution

CONTRASTS = (("geometry", "v3"), ("recovery", "geometry"), ("context", "geometry"),
             ("v52", "geometry"), ("v52", "v3"))


def strata(data, test):
    """Partition space and time using only history strictly before a query."""
    step = resolution(data["name"])

    def key(lat, lon):
        a = np.floor(np.asarray(lat) / step + .5 + 1e-9).astype(np.int64)
        b = np.floor(np.asarray(lon) / step + .5 + 1e-9).astype(np.int64)
        return a * 10_000_000 + b

    # An event in the same cell at the query time cannot count as prior occupancy.
    cells, first = np.unique(key(data["la"], data["lo"]), return_index=True)
    q = key(test.la, test.lo)
    i = np.searchsorted(cells, q)
    pos = np.minimum(i, len(cells)-1)
    times = test.t.to_numpy()
    seen = (cells[pos] == q) & (data["t"][first[pos]] < times)
    end = np.searchsorted(data["t"], times, side="left")
    age = np.where(end > 0, times - data["t"][end-1], np.inf)
    return dict(occupancy={"previous": seen, "new": ~seen},
                regional_lag={"under_1m": age < 1/1440,
                              "1m_to_1h": (age >= 1/1440) & (age < 1/24),
                              "over_or_equal_1h": age >= 1/24})


def attribute(data, test, mult):
    """Each partition separately sums to the task-wide nats per event.

    Both sides use the same regional base, so only the integrated difference
    of corrections needs estimating. Empty-event strata still incur a penalty.
    """
    target = test.is_target.to_numpy()
    weight = test.L.to_numpy()
    total = int(target.sum())
    output = []
    for partition, groups in strata(data, test).items():
        for label, mask in groups.items():
            events, controls = target & mask, ~target & mask
            for model, ref in CONTRASTS:
                g, r = mult[model], mult[ref]
                observed = float(np.log(g[events] / r[events]).sum())
                increase = float(np.dot(weight[controls], g[controls] - r[controls]))
                output.append(dict(dataset=data["name"], partition=partition, group=label,
                                   model=model, reference=ref, events=int(events.sum()),
                                   controls=int(controls.sum()), log_ratio_sum=observed,
                                   count_difference=increase, nats_per_all_events=(observed - increase)/total))
    return pd.DataFrame(output)
