"""Fetch immutable inputs and validate the decoded station records."""
import argparse
from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path
import time
from urllib.request import urlopen

import numpy as np

ROOT = Path(__file__).resolve().parent
WEIGHTS = {
    "instance.json.v2": "d0f33eb054818b6eef1dcf090947f7239b68f290c2e9180d9a807df325300182",
    "instance.pt.v2": "dddcc3d872106a8cd2013ce7a035c972a7f435749b5c02a015efd5ce3767da6d",
}
MODEL_URL = "https://hifis-storage.desy.de/Helmholtz/HelmholtzAI/SeisBench/models/v3/phasenet/"
FDSN = "https://service.scedc.caltech.edu/fdsnws/dataselect/1/query"
FS = 100


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def panel():
    events = json.loads((ROOT / "inputs.json").read_text())
    stations = [s for e in events for s in e["sites"]]
    ids = [k for e in events for k in (e["event"], e["template"]["id"])]
    if ([e["split"] for e in events] != ["calibration"]*4 + ["test"]*4
            or any(len(e["sites"]) != 3 for e in events) or len(set(stations)) != 24
            or len(set(ids)) != 16 or [e["time"] for e in events] != sorted(e["time"] for e in events)):
        raise ValueError("Expected separate stations and events in chronological order")
    return events


def source(event, station, kind):
    if kind == "tpl":
        origin = datetime.fromisoformat(event["template"]["time"])
        start, end = -30, 60
    else:
        origin = datetime.fromisoformat(event["time"]) - timedelta(days=7 if kind == "control" else 0)
        start, end = -180, 1260

    def stamp(offset):
        return (origin + timedelta(seconds=offset)).strftime("%Y-%m-%dT%H:%M:%S")

    url = (f"{FDSN}?net=CI&sta={station}&loc=--&cha=HHZ,HHN,HHE"
           f"&start={stamp(start)}&end={stamp(end)}")
    return f"{event['event']}_{station}_{kind}.ms", url, origin


def decode(path, station, expected, origin):
    from obspy import read, UTCDateTime

    st = read(str(path), format="MSEED")
    if len(st) != 3:
        raise ValueError(f"Missing or fragmented waveform {path.name}")
    h = hashlib.sha256()
    vectors, origins = [], []
    for comp in "ZNE":
        found = st.select(id=f"CI.{station}..HH{comp}")
        if len(found) != 1 or found[0].stats.sampling_rate != FS:
            raise ValueError(f"Unexpected channel or sample rate {path.name}")
        tr = found[0]
        if tr.data.dtype.kind != "i" or np.ma.is_masked(tr.data) or np.ptp(tr.data) == 0:
            raise ValueError(f"Invalid recorded counts {path.name}")
        h.update(f"{tr.id} {tr.stats.starttime.ns} {tr.stats.npts}\n".encode())
        h.update(tr.data.astype("<i4").tobytes())
        offset = round((UTCDateTime(origin) - tr.stats.starttime)*FS)
        origins.append(offset)
        vectors.append(tr.data)
    if h.hexdigest() != expected:
        raise ValueError(f"Changed waveform {path.name}")
    # Align each component to its nearest sample at the requested origin.
    before = min(origins)
    after = min(len(x)-i for x, i in zip(vectors, origins))
    if before < 0 or after < 0:
        raise ValueError("Origin outside trace")
    return np.stack([x[i-before:i+after] for x, i in zip(vectors, origins)]).astype(float), before


def station_data(folder, event, station):
    waves = {}
    for kind, expected in event["sites"][station]["sha256"].items():
        file, _, origin = source(event, station, kind)
        waves[kind] = decode(folder / file, station, expected, origin)
    return waves


def retrieve(path, url, validate):
    if path.exists():
        validate(path)
        return
    tmp = path.with_suffix(path.suffix + ".partial")
    try:
        for attempt in range(3):
            try:
                with urlopen(url, timeout=90) as response:
                    tmp.write_bytes(response.read())
                validate(tmp)
                tmp.replace(path)
                return
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(2**attempt)
    finally:
        tmp.unlink(missing_ok=True)


def check_weights(path):
    if digest(path) != WEIGHTS[path.name.removesuffix(".partial")]:
        raise ValueError(f"Unrecognized model file {path.name}")


def download(folder):
    folder.mkdir(exist_ok=True, parents=True)
    for filename in WEIGHTS:
        retrieve(folder / filename, MODEL_URL + filename, check_weights)
    for event in panel():
        for code, site in event["sites"].items():
            for kind, expected in site["sha256"].items():
                file, url, origin = source(event, code, kind)
                retrieve(folder / file, url, lambda p: decode(p, code, expected, origin))
        print("Verified", event["event"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    download(parser.parse_args().data)
