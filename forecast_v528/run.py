"""Compare a local parent axis with isotropic and rotated triggers."""
import numpy as np
import pandas as pd
from forecast_v527.run import HERE, cli, contrasts, save
from .direction import correction


def directional(out, sources, targets, block, amp, x, check, write):
    folder = HERE.parent/"results/v5.28"
    # Both arms contain times of availability, including the shift for small events.
    history = pd.concat([pd.DataFrame(dict(t=b.t,la=b.la,lo=b.lo))
                         for b in sources], ignore_index=True).sort_values(["t","la","lo"])
    tab = out[["split","block","start","end","events","delayed","delayed_charge"]].copy()
    for order, design in [(2,x),(4,check)]:
        delta = sum(a*correction(b,*targets,history,order) for a,b in zip(amp[1:],sources))
        if np.any(np.abs(delta) > .75000001*(design[:,1:]@amp[1:])):
            raise ValueError("Angular bound exceeded")
        for model,sign in [("aligned",1.),("rotated",-1.)]:
            logs = np.log(design@amp+sign*delta)
            scores = np.bincount(block, weights=logs, minlength=len(tab))-tab.delayed_charge
            if order == 2:
                tab[model] = scores
            else:
                tab[model+"_quad_delta"] = scores-tab[model]
    print(tab.groupby("split")[["aligned_quad_delta","rotated_quad_delta"]].sum())
    summary = contrasts(tab,[("aligned","delayed"),("aligned","rotated")])
    print(summary.to_string(index=False))
    save(tab,folder/"blocks.csv",write)
    save(summary,folder/"summary.csv",write)


if __name__ == "__main__":
    cli(directional)
