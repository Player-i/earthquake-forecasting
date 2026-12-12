"""Compact, non-executable checkpoint format for exact CPU replay."""
from base64 import b64decode, b64encode
from hashlib import sha256
import json

import numpy as np


def schema():
    for net in ("time", "space", "mark"):
        for i in range(6):
            n = 1 if i == 0 else 32
            m = 1 if i == 5 else 32
            yield f"{net}.{i}.weight", (m, n)
            if net == "mark":
                yield f"{net}.{i}.bias", (m,)


def encode(model):
    values = dict(model)
    arrays = values.pop("weights")
    if list(arrays) != [key for key, _ in schema()]:
        raise ValueError("Unexpected weights")
    raw = b""
    for key, shape in schema():
        x = np.asarray(arrays[key], dtype="<f4")
        if x.shape != shape or not np.isfinite(x).all():
            raise ValueError("Invalid weight matrix")
        raw += x.tobytes()
    values["float32_le"] = b64encode(raw).decode("ascii")
    values["sha256"] = sha256(raw).hexdigest()
    return json.dumps(values, indent=2)+"\n"


def decode(path):
    if path.stat().st_size > 100_000:
        raise ValueError("Unexpected checkpoint length")
    model = json.loads(path.read_text())
    data = b64decode(model.pop("float32_le"), validate=True)
    if sha256(data).hexdigest() != model.pop("sha256"):
        raise ValueError("Corrupt numeric checkpoint")
    x = np.frombuffer(data, dtype="<f4")
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite weight")
    arrays = {}
    for key, shape in schema():
        n = int(np.prod(shape))
        arrays[key] = x[:n].reshape(shape).tolist()
        x = x[n:]
    if len(x):
        raise ValueError("Excess model data")
    model["weights"] = arrays
    return model


def canonical_hash(model):
    text = json.dumps(model, separators=(",", ":"))+"\n"
    return sha256(text.encode("utf-8")).hexdigest()
