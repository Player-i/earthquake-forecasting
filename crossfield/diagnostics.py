"""Replay the fixed development fits, recording numerical convergence and fold scores."""
from importlib import import_module
from unittest.mock import patch
import json
import numpy as np
import pandas as pd
from . import search as s


def run():
    weights=s.verify('weights.json')['weights']
    s.verify('plan.json')
    w=np.array([weights[k] for k in s.NAMES])
    data=s.load('train.csv')
    saved=s.load('forward.csv')
    stats=[]
    scores=[]
    for year in [*s.YEARS,'refit']:
        t,z=(data,data) if year=='refit' else s.fold(data,year)
        parts=[z.p.values]
        for name in s.NAMES[1:]:
            mod=import_module('crossfield.'+name)
            method=next((fn for fn in ['minimize','minimize_scalar'] if hasattr(mod,fn)),None)
            record=dict(fold=year,component=name,train_n=len(t),solver=method or 'fixed')
            def trace(*a,**kw):
                result=underlying(*a,**kw)
                record.update(success=bool(result.success),status=str(result.message),
                              iterations=int(result.nit),objective=float(result.fun))
                return result
            def call():
                return mod.predict(t[s.FIELDS].reset_index(drop=True),t.y.to_numpy(float),
                                   z[s.FIELDS].reset_index(drop=True))
            if method is not None:
                underlying=getattr(mod,method)
                with patch.object(mod,method,trace):
                    parts.append(call())
            else:
                parts.append(call())
            stats.append(record)
        if year=='refit':
            continue
        x=np.column_stack(parts)
        a=saved[saved.year==year]
        np.testing.assert_array_equal(z.id.values,a.id.values)
        np.testing.assert_allclose(x,a[s.NAMES].values,atol=1e-12,rtol=0)
        p=x@w
        y=z.y.values
        g=s.logs(y,p)-s.logs(y,z.p.values)
        scores.append(dict(year=year,train=len(t),n=len(z),events=int(y.sum()),gain=np.exp(g.mean()),
                           brier=np.mean((p-y)**2),previous_brier=np.mean((z.p.values-y)**2)))
    s.save('optimizers.csv',pd.DataFrame(stats))
    s.save('years.csv',pd.DataFrame(scores))
    print(pd.DataFrame(scores).to_string(index=False))
    print('Solver issues:',[r for r in stats if r.get('success')==False])


if __name__=='__main__':
    run()
