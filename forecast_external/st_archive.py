"""Read the archived ST-NKF point-density forecast ledger, with no upstream code execution."""

from pathlib import Path
from hashlib import sha256
from io import BytesIO

import numpy as np
import pandas as pd


REVISION = "febc15aefc316cf128ea217bbd60321c88fbaab1"
REPOSITORY = "https://github.com/zhancx-edu/NeuralKernelFunction"
SHA256 = {
    "SCEDC_20": "e259dd724ec70e0ae02aa23269daf851a65ea22df482e8736d563f5272a8d48a",
    "SCEDC_25": "68f19735496996b66d3f80afa115f4d62fd730826436c4c595d56300c6569a74",
    "SCEDC_30": "ef80964ffcabac3679aaebd6d06c113bee38d29126f9706e4dbffa43b8ec1f7f",
    "ComCat": "2efaa809c54636eec3f972f747ca455748ef7604a2053c21afe06e437c8b64a2",
    "SaltonSea": "51ef046090f8d87bc7c8597b38ad2907f0167f4f8e02a76c8e422fa2208b78ca",
    "SanJac": "cd2ade97d7d38c7981cb7f7cd1da2d3997b1570a867a2d66426aff935d171a9a",
    "WHITE": "a01fb263a63d276b509857bc24fc21da9549db0fdea3b8679c231c79c460349e",
}
# Auxiliary, training, validation, evaluation, unused trailing rows, mean joint test score.
PANELS = {
    "SCEDC_20": (12373, 81433, 23484, 13071, 72, -5.059655307951114),
    "SCEDC_25": (4242, 25257, 9089, 5000, 23, -5.5149540033680005),
    "SCEDC_30": (1142, 6815, 3135, 1898, 5, -5.936913815546101),
    "ComCat": (14933, 40701, 14741, 21888, 0, -7.061842905533789),
    "SaltonSea": (2144, 36639, 2683, 4104, 0, -0.22194367253569675),
    "SanJac": (1672, 11770, 3449, 4400, 0, -4.486496387749773),
    "WHITE": (2196, 18548, 13812, 24080, 0, -2.382560406628775),
}
SCORES = ("logli_t", "logli_s", "logli_ts", "loglam_t", "loglam_ts", "intlam")


def _validate(frame, name):
    aux, train, val, test, extra, mean = PANELS[name]
    expected = np.repeat(["", "train", "val", "test", ""], [aux, train, val, test, extra])
    if not np.array_equal(frame["step"].fillna("").to_numpy(), expected):
        raise ValueError(f"{name}: inconsistent forecast periods")
    cols = ["latitude", "longitude", "x", "y", "time_days", "magnitude"]
    if not np.isfinite(frame[cols].to_numpy()).all() or not frame.iloc[:, 0].is_unique:
        raise ValueError(f"{name}: invalid events")
    t = frame["time_days"].to_numpy()
    if not (np.diff(t) > 0).all():
        raise ValueError(f"{name}: event times must be strictly increasing")
    scored = frame.loc[frame["step"] == "test"]
    if not np.isfinite(scored[list(SCORES)].to_numpy()).all():
        raise ValueError(f"{name}: missing forecast scores")
    if name.startswith("SCEDC"):
        if not np.array_equal(expected == "test", (t >= 16071) & (t <= 18262)):
            raise ValueError(f"{name}: unexpected testing dates")
        if (frame["magnitude"] < int(name[-2:]) / 10).any():
            raise ValueError(f"{name}: magnitude below threshold")
    joint = scored["logli_ts"].to_numpy()
    # The public export has single-precision roundoff. Keep all signed intlam values.
    for estimate in (scored.logli_t + scored.logli_s, scored.loglam_ts - scored.intlam):
        if not np.allclose(estimate, joint, rtol=0, atol=3e-6):
            raise ValueError(f"{name}: inconsistent likelihood components")
    if abs(joint.mean() - mean) > 1e-10:
        raise ValueError(f"{name}: archived test mean changed")


def read(root, name):
    """Return all original rows. Only step == 'test' belongs to the assessment.

    root is a checkout of NeuralKernelFunction at REVISION. These are the authors'
    per-event CSVs. They do not match any identified training seed in the run log.
    """
    if name not in SHA256:
        raise ValueError(f"unknown ST-NKF archive {name!r}")
    path = Path(root) / "csv" / f"{name}_neural_neural_neural.csv"
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != SHA256[name]:
        raise ValueError(f"unexpected SHA-256 for {path} at {REVISION}")
    frame = pd.read_csv(BytesIO(raw), float_precision="round_trip")
    _validate(frame, name)
    return frame
