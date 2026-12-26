"""Paired autumn scores. Ignore December discovery refreshes that change eligibility."""
import argparse
import math
import pandas as pd
from forecast_v523.inference import contrasts, groups
from forecast_v523.independent import logscore, probability
from .verify import prepare, DEST, Path


def summary(data):
    rows = []
    for level in (3,4):
        part = data[data.threshold==level].sort_values(["t0","vid"]).reset_index(drop=True)
        if len(part)!=12 or not part.vid.is_unique or not part.d.eq(2.).all() or not (part.s>=part.d).all():
            raise ValueError("Changed target calendar")
        part["component"] = groups(part)
        for subset, chosen in (("autumn",part),("high",part[part.mcat>3]),("low",part[part.mcat<=3])):
            if level==4 and subset!="autumn":
                continue
            rows.extend(contrasts(chosen,subset,level))
        # Independent scalar probability and score, with no vectorized predictor calls.
        diff = math.fsum(logscore(probability(level,r.n,r.d,r.s), r.y) - logscore(r.p,r.y)
                         for r in part.itertuples())
        primary, = [r for r in rows if r["model"]=="gamma" and r["threshold"]==level
                    and r["panel"]=="autumn"]
        if abs(math.exp(diff/len(part))-primary["gain"]) > 1e-10:
            raise ValueError("Point check failed")
    return pd.DataFrame(rows)


def run(directory,write=False,refresh=False):
    versions,_ = prepare(directory,False)
    locked = pd.read_csv(DEST/"manifest.csv",keep_default_na=False)
    # USGS GeoJSON response timestamps change even when all earthquake records agree.
    if refresh:
        pd.testing.assert_frame_equal(versions.drop(columns="labels_sha256"),
                                      locked.drop(columns="labels_sha256"))
        if write:
            raise ValueError("A new verification vintage cannot replace the original")
    else:
        pd.testing.assert_frame_equal(versions,locked)
    again, data = prepare(directory, True)
    pd.testing.assert_frame_equal(again,versions)
    result = summary(data)
    path = DEST/"summary.csv"
    if write:
        result.to_csv(path, index=False, mode="x")
    pd.testing.assert_frame_equal(result,pd.read_csv(path),rtol=1e-10,atol=1e-10)
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--write",action="store_true")
    parser.add_argument("--refresh",action="store_true")
    args = parser.parse_args()
    print(run(args.folder,args.write,args.refresh).to_string(index=False))
