"""Independent weekly V5.29/V5.41 check. No production forecast imports."""
import argparse
import csv
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np
from scipy.special import logsumexp, roots_genlaguerre

DAY = 86400000


def check(ok, why):
    if not ok:
        raise ValueError(why)


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def predict(times, n4, cutoff, start, mc):
    """Integrate both Gamma priors directly via tensor Gauss-Laguerre.

    Absorb the survival integrals into the two rates. At each q the
    remaining likelihood is a polynomial of degree <= n in both rates.
    Sum in log space to handle longer histories.
    """
    n = len(times)
    x, w = roots_genlaguerre(n // 2 + 1, -.75)
    y, v = roots_genlaguerre(n // 2 + 1, -.90)
    lw = np.log(w / sum(w))
    lv = np.log(v / sum(v))

    def integral(q):
        a = 2 + math.log(1 + cutoff / .05) + q * math.log(1 + 7 / (start + .05))
        b = 35 + cutoff + 7*q
        base = lw + .25 * math.log(2/a)
        both = base[:, None] + lv + .1 * math.log(35/b)
        for t in times:
            intensity = x / (a * (t + .05))
            base += np.log(intensity)
            both += np.log(intensity[:, None] + y/b)
        alone = logsumexp(base)
        together = logsumexp(both)
        return np.array([alone, np.logaddexp(alone, together), together])

    normalizer = integral(0)
    q4 = (n4 + .1 + 10 ** max(-1, min(0, mc-4))) / (n+2)
    declining, joint, persistent = np.array(
        [-np.expm1(integral(q)-normalizer) for q in (1, q4)]
    ).T
    inclusion = math.exp(normalizer[2]-normalizer[1])
    gated = declining + max(0, 2*inclusion-1)*(persistent-declining)
    return dict(candidate=declining, mixture=joint, persistent=persistent, gate=gated)


def release(r, work):
    def load(key, name):
        body = (work / "raw" / r["update_time"] / name).read_bytes()
        check(sha256(body).hexdigest() == r[key], "product hash")
        return json.loads(body)

    data = load("data_sha256", "forecast_data.json")
    public = load("forecast_sha256", "forecast.json")
    origin = data["mainshock"]["mainshock_time"]
    lo, hi = int(r["t0"]), int(r["t1"])
    cutoff = data["results"]["catalog_end_time"]
    update = int(r["update_time"])
    check(origin < cutoff <= public["creationTime"] <= update <= int(r["index_time"])
          <= lo-300000 and hi-lo == 7*DAY, "release clocks")
    check(data["results"]["catalog_start_time"] <= origin+3 and
          cutoff <= data["creation_time_millis"] <= update, "technical exposure")
    cat = data["catalog"]
    check(cat["ForecastCatalog"] == 45001, "catalog version")
    count = cat["eqk_count"]
    check(0 <= count == data["results"]["catalog_eqk_count"] <= len(cat["mag_time_list"]),
          "packed catalog size")
    ages, n4 = [], 0
    for packed in cat["mag_time_list"][:count]:
        t, mag = divmod(packed, 32768)
        ms = t % (2**46) - 2**45
        check(ms <= cutoff, "future report")
        if ms >= origin+3 and mag >= 16384+2950:
            ages.append((ms-origin)/DAY)
            n4 += mag >= 16384+3950
    obs = {x["magnitude"]: x["count"] for x in public["observations"]}
    check((len(ages), n4) == (obs[3], obs[4]), "reported M3/4 counts")
    [week] = [x for x in public["forecast"] if x["label"] == "1 Week"]
    check((week["timeStart"], week["timeEnd"]) == (lo, hi), "week mismatch")
    issued = {x["magnitude"]: x["probability"] for x in week["bins"]}
    mc = public["model"]["parameters"]["Mcat"]
    estimates = predict(ages, n4, (cutoff-origin)/DAY, (lo-origin)/DAY, mc)
    def corrected(m):
        level = max(mc, m)
        j = math.floor(level)
        if level == j or issued[j] == issued[j+1]:
            return issued[j]
        def hazard(k):
            return -math.log1p(-max(1e-12, min(1-1e-12, issued[k])))
        h = hazard(j)**(j+1-level) * hazard(j+1)**(level-j)
        return min(issued[j], max(issued[j+1], -math.expm1(-h)))

    estimates["usgs"] = np.array([issued[3], issued[4]])
    estimates["hard"] = np.array([corrected(3), corrected(4)])
    estimates["proxy"] = (estimates["hard"] + estimates["usgs"])/2
    estimates["half"] = (estimates["candidate"] + estimates["usgs"])/2
    line = ",".join(f"{x:.10f}" for k in sorted(estimates) for x in estimates[k])
    check(sha256(line.encode()).hexdigest() == r["prediction_sha256"], "prediction hash")
    return estimates, data["parameters"]


def archived(data, releases, forecasts):
    archive = data / "scored.csv.gz"
    check(sha256(archive.read_bytes()).hexdigest() ==
          "4e1738d2ca43030d7c89bac0de1a52dd09d0eed7fa6100a04812d0cd51fcda2e", "archive")
    mapping = {r["vid"]: (r, p) for r, (p, _) in zip(releases, forecasts, strict=True)}
    found = {k: {} for k in mapping}
    with gzip.open(archive, "rt") as f:
        for x in csv.DictReader(f):
            k = x["vid"]
            if (k not in mapping or x["kind"] != "issued" or x["label"] != "1 Week"
                    or x["above_main"] != "False" or float(x["mag"]) not in (3, 4)):
                continue
            r, p = mapping[k]
            m = int(float(x["mag"]))
            check(x["complete"] == "True" and m not in found[k] and
                  (x["t0"], x["t1"]) == (r["t0"], r["t1"]), "incomplete week")
            check(abs(float(x["prob"]) - p["usgs"][m-3]) < 1e-12, "archived forecast")
            found[k][m] = float(x["N"]) > 0
    check(all(d[3] >= d[4] for d in found.values()), "nested counts")
    return [int(d[3])+int(d[4]) for d in found.values()]


def unit(lat, lon):
    a, b = math.radians(lat), math.radians(lon)
    return np.array([math.cos(a)*math.cos(b), math.cos(a)*math.sin(b), math.sin(a)])


def direct(work, root, releases, forecasts):
    pins = {r["vid"]: r["content_sha256"] for r in rows(root/"responses.csv")}
    result = []
    for r, (_, params) in zip(releases, forecasts, strict=True):
        a, b = int(r["t0"]), int(r["t1"])
        path = work / "targets" / r["update_time"] / (r["event"] + ".targets")
        doc = json.loads(path.read_bytes())
        meta = doc["metadata"]
        check(meta["status"] == 200 and meta["generated"] >= b + 28*DAY and
              meta["count"] == len(doc["features"]) < 20000, "incomplete targets")
        circle = params["aftershock_search_region"]
        center = unit(circle["center"]["lat"], circle["center"]["lon"])
        chord = 2*math.sin(math.radians(circle["radius"]/111.12)/2)
        exclude = set(json.loads(r["mainshock_aliases"]))
        records = []
        maximum = -math.inf
        for item in doc["features"]:
            p = item["properties"]
            x, y, z = item["geometry"]["coordinates"]
            records.append([item["id"], p["type"], p["time"], p["mag"], [x,y,z]])
            if (item["id"] not in exclude and p["type"] == "earthquake"
                    and a <= p["time"] < b and params["min_depth"] <= z <= params["max_depth"]
                    and np.linalg.norm(unit(y, x)-center) <= chord):
                maximum = max(maximum, p["mag"])
        data = json.dumps([r["vid"], sorted(records)], separators=(",", ":")).encode()
        check(sha256(data).hexdigest() == pins[r["vid"]], "direct targets changed")
        result.append(int(maximum >= 2.95) + int(maximum >= 3.95))
    return result


def run(version, data, work, score):
    root = Path("results") / f"v5.{version}"
    releases = [r for r in rows(root/"manifest.csv") if r["status"] == "ok"]
    check(0 < len(releases) == len({r["event"] for r in releases}), "repeated sequence")
    forecasts = [release(r, work) for r in releases]
    print("Reconstructed", len(releases), "admissible forecasts")
    if not score:
        return
    if version == 67:
        y = archived(data, releases, forecasts)
    else:
        y = direct(work, root, releases, forecasts)
    print("Weekly maximum classes", [y.count(i) for i in range(3)])
    scores = {}
    for key in forecasts[0][0]:
        pairs = np.array([p[key] for p, _ in forecasts])
        a, b = pairs.T
        check(((a >= b) & (a <= 1) & (b >= 0)).all(), "invalid forecast")
        masses = np.maximum(np.stack((1-a, a-b, b), axis=1), 1e-6)
        scores[key] = np.log(masses[np.arange(len(y)), y] / masses.sum(axis=1))
    table = rows(root/"summary.csv")
    for ref in ("usgs", "mixture", "proxy", "persistent", "gate", "half", "hard"):
        [row] = [r for r in table if r["panel"] == "all" and r["reference"] == ref
                 and r["target"] == "joint" and r["model"] == "candidate"]
        d = scores["candidate"]-scores[ref]
        check(int(row["groups"]) == int(row["decisions"]) == len(d), "not singleton groups")
        draw = np.random.default_rng(529).integers(len(d), size=(10000,len(d)))
        quant = np.exp(np.quantile(d[draw].mean(axis=1), [.025,.975]))
        gain = math.exp(d.mean())
        for key, x in zip(("gain","delta_nats","low","high"), (gain,d.sum(),*quant), strict=True):
            check(abs(float(row[key])-x) < 1e-9, key+" mismatch")
        print(f"V5.{version} vs {ref} gain={gain:.10f} nats={d.sum():.9f} "
              f"wins={sum(d>0)} CI95={quant[0]:.9f},{quant[1]:.9f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", type=int, choices=[67,68])
    parser.add_argument("data", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    run(args.version, args.data, args.work, args.score)
