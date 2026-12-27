"""Fixed family ablations and the equal-weight intensity pool."""
import pandas as pd

from forecast_v5 import geometry
from forecast_v5.learner import predict
from . import context, recovery


def fit_all(name, base, train, test):
    multipliers, alpha = {}, {}

    def fit(arm, tr, te):
        print(name, "training", arm, flush=True)
        multipliers[arm], alpha[arm] = predict(name, tr, te)

    fit("v3", train, test)
    train_geo, test_geo = (geometry.augment(base, f) for f in (train, test))
    fit("geometry", train_geo, test_geo)
    for arm, module in (("recovery", recovery), ("context", context)):
        fit(arm, pd.concat([train_geo, module.augment(base, train)], axis=1),
            pd.concat([test_geo, module.augment(base, test)], axis=1))
    multipliers["v52"] = sum(multipliers[k] for k in ("geometry", "recovery", "context")) / 3
    return multipliers, alpha
