"""Check the forecast assembly with deterministic synthetic learners."""
from types import SimpleNamespace

import numpy as np
import pandas as pd

from forecast_v54 import benchmark


def test_ensemble_uses_equal_intensity_and_same_history(monkeypatch):
    base = SimpleNamespace()
    train = pd.DataFrame({"query": [1., 2.]})
    test = pd.DataFrame({"query": [3., 4., 5.]})

    def extra(cols):
        def apply(parent, f):
            assert parent is base
            return pd.DataFrame({k: f["query"] for k in cols}, index=f.index)
        return apply

    monkeypatch.setattr(benchmark.geometry, "augment", lambda b, f: f.assign(geometry=1))
    monkeypatch.setattr(benchmark.context, "augment", extra(["context"]))
    monkeypatch.setattr(benchmark.recovery, "augment", extra(["recovery"]))
    a, b = benchmark.features.SPATIAL, benchmark.features.VISIBILITY
    monkeypatch.setattr(benchmark.features, "augment", extra(a+b))
    inputs = []

    def predict(name, tr, te):
        assert name == "toy"
        assert list(tr.columns) == list(te.columns)
        assert tr["query"].equals(train["query"])
        assert te["query"].equals(test["query"])
        inputs.append(list(tr.columns))
        return np.arange(1, 4) * len(inputs)**2, 0.

    monkeypatch.setattr(benchmark, "predict", predict)
    mult, _ = benchmark.fit_all("toy", base, train, test)
    assert inputs[0] == ["query"] and inputs[1] == ["query", "geometry"]
    assert [x[2:] for x in inputs[2:]] == [
        ["recovery"], ["context"], list(a), list(b), list(a+b)]
    for label, high in [("v52", 4), ("v54", 7)]:
        expected = np.mean(np.arange(2, high + 1)**2)
        np.testing.assert_allclose(mult[label], expected * np.arange(1, 4))
