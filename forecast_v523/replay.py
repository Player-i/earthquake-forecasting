"""Lock retrieved OAF versions before scoring. All raw files remain external."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import pandas as pd

from . import decoder, labels
from .cohort import DAY, candidates

DEST = Path(__file__).resolve().parents[1]/"results/v5.23"
COHORT = "7013134e2a97f4a14622afe6219afb8814e84c20da1c91a1599de04d9c9852f5"


def read_file(path, digest):
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError("Corrupt product")
    return json.loads(data)


def check(cond, msg):
    if not cond:
        raise ValueError(msg)


def features(row, version, cache):
    update, start = int(row.update_time), int(row.t0)
    check(update <= int(row.index_time) < start, "late_index")
    path = cache / str(update)
    f = read_file(path/"forecast.json", row.forecast_sha256)
    fd = read_file(path/"forecast_data.json", row.data_sha256)
    params, result = fd["parameters"], fd["results"]
    origin = fd["mainshock"]["mainshock_time"]
    cutoff = result["catalog_end_time"]
    check(origin == version.ms_time and cutoff == version.cat_end and
          cutoff <= f["creationTime"] == version.creation_time and
          DAY <= f["creationTime"] - origin <= 7*DAY, "clock_mismatch")
    check(f["model"]["name"] == version.model_name, "different_model")
    decoder.read(fd, f, update)
    bounds = params["aftershock_search_region"]
    lat, lon = bounds["center"]["lat"], bounds["center"]["lon"]
    radius = bounds["radius"]
    check(np.allclose([lat,lon,radius,params["min_depth"],params["max_depth"]],
                      [version.reg_lat,version.reg_lon,version.reg_radius,
                       version.min_depth,version.max_depth], rtol=0,atol=1e-8), "region_mismatch")
    window, = [w for w in f["forecast"] if w["timeStart"] == start and
               w["timeEnd"] == start + 7*DAY]
    out = []
    for m in (3,4):
        p, = [b["probability"] for b in window["bins"] if b["magnitude"] == m]
        n, = [b["count"] for b in f["observations"] if b["magnitude"] == m]
        check(0<=p<=1 and n>=0, "invalid_input")
        out.append(dict(vid=row.vid, t0=start, lat=lat, lon=lon, radius=radius,
                        threshold=m, p=p, n=n, d=(cutoff-origin)/DAY, s=(start-origin)/DAY,
                        mcat=f["model"]["parameters"]["Mcat"]))
    return out


def prepare(folder, index, cache):
    versions = pd.read_csv(labels.checked(folder,"versions_qc.csv.gz"),low_memory=False,
                           float_precision="round_trip").set_index("vid",verify_integrity=True)
    labels.checked(folder,"scored.csv.gz")
    cohort = candidates(folder)
    check(sha256(cohort.to_csv(index=False).encode()).hexdigest()==COHORT, "cohort_changed")
    meta = pd.read_csv(index, keep_default_na=False)
    check(meta[cohort.columns].equals(cohort.reset_index(drop=True)), "unmatched_index")
    keep = []
    for row in meta.itertuples():
        if row.status != "ok":
            continue
        try:
            keep.extend(features(row, versions.loc[row.vid], cache))
        except FileNotFoundError:
            meta.loc[row.Index,"status"] = "unavailable"
        except ValueError as e:
            if str(e) != "late_index":
                raise
            meta.loc[row.Index,"status"] = str(e)
    manifest = meta.drop(columns=["forecast_url","data_url"])
    return manifest, pd.DataFrame(keep)


def verified(folder, index, cache, manifest):
    data, x = prepare(folder,index,cache)
    check(data.to_csv(index=False).encode()==manifest.read_bytes(), "release_manifest_mismatch")
    targets = data[data.status=="ok"]
    y = labels.counts(folder, targets)
    conflicts = labels.crosscheck(folder,targets,y)
    if conflicts:
        raise ValueError(f"Verification discrepancies: {len(conflicts)}")
    x["y"] = [int(y[r.vid][r.threshold-3]>0) for r in x.itertuples()]
    return x


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["lock","run","verify"])
    for arg in ("folder","index","cache"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--dest", type=Path, default=DEST)
    args = parser.parse_args()
    files = args.folder, args.index, args.cache
    manifest = args.dest/"manifest.csv"
    if args.action=="lock":
        args.dest.mkdir(exist_ok=True,parents=True)
        data, _ = prepare(*files)
        data.to_csv(manifest,index=False,mode="x")
        print(data.status.value_counts())
    else:
        from .inference import summarize
        result = summarize(verified(*files,manifest))
        path = args.dest/"summary.csv"
        if args.action=="run":
            result.to_csv(path,index=False,mode="x")
        pd.testing.assert_frame_equal(result,pd.read_csv(path),rtol=1e-10,atol=1e-10)
        print(result[result.model=="gamma"].to_string(index=False))
