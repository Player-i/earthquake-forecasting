"""Independent V5.63 and V5.64 verifier, no forecast modules imported."""

import argparse
import collections
import csv
import gzip
import hashlib
import itertools
import json
import math
import pathlib

import numpy as np
from scipy.special import roots_genlaguerre

DAY = 86400000
P = pathlib.Path


def rows(p):
    with open(p) as f:
        return list(csv.DictReader(f))


def read(p, sha):
    b = p.read_bytes()
    assert hashlib.sha256(b).hexdigest() == sha
    return json.loads(b)


def predicted(t, n4, d, s, mc):
    # Integrate latent productivity and background directly, Gaussian
    # quadrature exact for the remaining degree-n polynomial.
    z = np.asarray(t) + 0.05
    n = len(t)
    x, u = roots_genlaguerre(1 + n // 2, -0.75)
    y, v = roots_genlaguerre(1 + n // 2, -0.90)
    u /= sum(u)
    v /= sum(v)

    def integ(q):
        a = 2 + math.log(1 + d / 0.05) + q * math.log(1 + 30 / (s + 0.05))
        b = 35 + d + q * 30
        burst = x[:, None, None] / (a * z)
        prod = np.prod(burst + y[None, :, None] / b, axis=-1)
        m0 = (2 / a) ** 0.25 * (u @ np.prod(burst[:, 0], axis=-1))
        m1 = (2 / a) ** 0.25 * (35 / b) ** 0.1 * (u @ prod @ v)
        return np.array([m0 + m1, m0, m1])

    denom = integ(0)

    def prob(q):
        c, nested, persistent = 1 - integ(q) / denom
        gate = nested + max(0, 2 * denom[2] / denom[0] - 1) * (persistent - nested)
        return c, nested, persistent, gate

    q4 = (n4 + 0.1 + 10 ** min(0, max(-1, mc - 4))) / (n + 2)
    return dict(
        zip(
            ("candidate", "nested", "persistent", "gate"),
            np.array([prob(1), prob(q4)]).T,
        )
    )


def release(r, base):
    dr = base / "raw" / r["update_time"]
    o = read(dr / "forecast_data.json", r["data_sha256"])
    f = read(dr / "forecast.json", r["forecast_sha256"])
    start, end = int(r["t0"]), int(r["t1"])
    origin = o["mainshock"]["mainshock_time"]
    cut = o["results"]["catalog_end_time"]
    assert (
        origin
        < cut
        <= f["creationTime"]
        <= int(r["update_time"])
        <= int(r["index_time"])
        <= start - 300000
    )
    assert end - start == 30 * DAY
    assert o["catalog"]["ForecastCatalog"] == 45001
    ages = []
    n4 = 0
    for n in o["catalog"]["mag_time_list"][: o["catalog"]["eqk_count"]]:
        dt, mag = divmod(n, 32768)
        ms = dt % (2**46) - 2**45
        assert ms <= cut
        if ms >= origin + 3 and mag >= 16384 + 2950:
            n4 += int(mag >= 16384 + 3950)
            ages.append((ms - origin) / DAY)
    counts = {i["magnitude"]: i["count"] for i in f["observations"]}
    assert (len(ages), n4) == (counts[3], counts[4])
    p = predicted(
        ages,
        n4,
        (cut - origin) / DAY,
        (start - origin) / DAY,
        f["model"]["parameters"]["Mcat"],
    )
    [w] = [w for w in f["forecast"] if w["timeStart"] == start and w["timeEnd"] == end]
    bins = {b["magnitude"]: b["probability"] for b in w["bins"]}
    p["usgs"] = np.array([bins[3], bins[4]])
    p["half"] = (p["usgs"] + p["nested"]) / 2
    line = ",".join(f"{x:.10f}" for k in sorted(p) for x in p[k])
    if "prediction_sha256" in r:
        assert hashlib.sha256(line.encode()).hexdigest() == r["prediction_sha256"]
    return p, o


def bounds(d):
    n = len(d)
    # Collapse equally weighted ordered bootstrap draws to multinomial counts.
    # Intervals use the inverse empirical CDF. The two-sided sign-flip
    # test assumes independent differences symmetric about zero.
    values = []
    for comb in itertools.combinations_with_replacement(range(n), n):
        weight = math.factorial(n) // math.prod(
            math.factorial(k) for k in collections.Counter(comb).values()
        )
        values.append((sum(d[i] for i in comb) / n, weight))
    x, w = map(np.array, zip(*sorted(values)))
    assert sum(w) == n**n
    interval = np.exp(x[np.searchsorted(np.cumsum(w), np.array([0.025, 0.975]) * n**n)])
    prob = (
        sum(
            abs(sum(x * y for x, y in zip(d, s))) >= abs(sum(d)) - 1e-12
            for s in itertools.product([-1, 1], repeat=n)
        )
        / 2**n
    )
    return interval, prob


def run(version, base, data, score=False):
    if not __debug__:
        raise RuntimeError("Audit requires Python assertions")
    root = P("results") / f"v5.{version}"
    releases = rows(root / "manifest.csv")
    n = 5 if version == 63 else 9
    assert len(releases) == len({r["event"] for r in releases}) == n
    assert all(r["status"] == "ok" and r["prediction_sha256"] for r in releases)
    forecasts = [release(r, base) for r in releases]
    print("reconstructed", len(releases))
    if not score:
        return
    labels = outcomes(version, base, root, releases, forecasts, data)
    print("Maximum class counts <M3, M3 to <M4, M4+", [labels.count(i) for i in range(3)])
    logs = collections.defaultdict(list)
    for (p, o), label in zip(forecasts, labels):
        for k, (a, b) in p.items():
            masses = np.maximum(np.array([1 - a, a - b, b]), 1e-6)
            logs[k].append(math.log(masses[label] / sum(masses)))
    subsets = [np.ones(len(releases), dtype=bool)]
    if version == 64:
        subsets.append(
            np.array([r["event"] not in ("us7000tgb6", "us7000te4b") for r in releases])
        )
    for mask in subsets:
        for ref in ("usgs", "nested", "persistent", "gate", "half"):
            d = np.subtract(logs["candidate"], logs[ref])[mask]
            ledger = "summary.csv" if mask.all() else "sensitivity.csv"
            [row] = [r for r in rows(root / ledger) if r["reference"] == ref
                     and r["model"] == "candidate" and r["target"] == "joint"]
            assert int(row["groups"]) == int(row["decisions"]) == len(d)
            assert abs(float(row["gain"]) - math.exp(d.mean())) < 1e-10
            assert abs(float(row["delta_nats"]) - d.sum()) < 1e-10
            (lo, hi), pvalue = bounds(d)
            print(
                f"V5.{version} n={len(d)} vs {ref} gain={math.exp(d.mean()):.12f} "
                f"nats={d.sum():.12f} wins={sum(d > 0)} "
                f"paired95=[{lo:.9f},{hi:.9f}] sign_flip_p={pvalue:.9f}"
            )


def unit(lat, lon):
    a, b = math.radians(lat), math.radians(lon)
    return np.array([math.cos(a) * math.cos(b), math.cos(a) * math.sin(b), math.sin(a)])


def outcomes(version, base, root, releases, forecasts, data):
    if version == 63:
        archive = data / "scored.csv.gz"
        assert (
            hashlib.sha256(archive.read_bytes()).hexdigest()
            == "4e1738d2ca43030d7c89bac0de1a52dd09d0eed7fa6100a04812d0cd51fcda2e"
        )
        mapping = {r["vid"]: r for r in releases}
        found = {k: {} for k in mapping}
        with gzip.open(archive, "rt") as file:
            for row in csv.DictReader(file):
                k = row["vid"]
                if (
                    k not in mapping
                    or row["kind"] != "issued"
                    or row["label"] != "1 Month"
                    or row["above_main"] != "False"
                ):
                    continue
                m = float(row["mag"])
                if m not in (3, 4):
                    continue
                assert (
                    row["t0"] == mapping[k]["t0"]
                    and row["t1"] == mapping[k]["t1"]
                    and row["complete"] == "True"
                )
                assert m not in found[k]
                found[k][m] = float(row["N"]) > 0
        return [int(d[3]) + int(d[4]) for d in found.values()]
    pins = {r["vid"]: r["content_sha256"] for r in rows(root / "responses.csv")}
    labels = []
    for r, (_, o) in zip(releases, forecasts):
        a, b = int(r["t0"]), int(r["t1"])
        targets = base / "targets" / r["update_time"] / (r["event"] + ".targets")
        data = json.loads(targets.read_bytes())
        assert (
            data["metadata"]["generated"] >= b + 28 * DAY
            and data["metadata"]["count"] == len(data["features"]) < 20000
        )
        params = o["parameters"]
        circ = params["aftershock_search_region"]
        center = unit(circ["center"]["lat"], circ["center"]["lon"])
        chord = 2 * math.sin(math.radians(circ["radius"] / 111.12) / 2)
        aliases = set(json.loads(r["mainshock_aliases"]))
        records = []
        maximum = -math.inf
        for item in data["features"]:
            p = item["properties"]
            lon, lat, z = item["geometry"]["coordinates"]
            records.append([item["id"], p["type"], p["time"], p["mag"], [lon, lat, z]])
            if (
                item["id"] in aliases
                or p["type"] != "earthquake"
                or not a <= p["time"] < b
            ):
                continue
            if (
                params["min_depth"] <= z <= params["max_depth"]
                and np.linalg.norm(unit(lat, lon) - center) <= chord
            ):
                maximum = max(maximum, p["mag"])
        check = json.dumps([r["vid"], sorted(records)], separators=(",", ":")).encode()
        assert hashlib.sha256(check).hexdigest() == pins[r["vid"]]
        labels.append(int(maximum >= 2.95) + int(maximum >= 3.95))
    return labels


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "work63", "work64"):
        parser.add_argument(name, type=P)
    parser.add_argument(
        "--score",
        action="store_true",
        help="read locked outcomes and print diagnostics",
    )
    parser.add_argument("--only", type=int, choices=[63, 64])
    args = parser.parse_args()
    for version, base in [(63, args.work63), (64, args.work64)]:
        if args.only in (None, version):
            run(version, base, args.data, args.score)
