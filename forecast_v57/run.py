"""Forecast angular structure with two source-centered harmonics."""
import numpy as np

from forecast_v55 import score
from forecast_v52.queries import resolution
from . import crossing


def candidates(p):
    """Two harmonics, a second-only arm, a rotation and a short-distance exclusion."""
    a, b = crossing.tilt(p.base, p.frame)
    c, d = crossing.tilt(p.base, p.frame, .5)
    ref = p.mult["v54"]
    arms = dict(v57=ref * (1 + .25*a + .15*b), axis=ref * (1 + .25*a),
                rotated=ref * (1 + .25*a - .15*b), wide=ref * (1 + .25*c + .15*d))
    for g in arms.values():
        if np.any((g < .68*ref) | (g > 1.32*ref)):
            raise ValueError("Spatial correction out of bounds")
    pairs = [(k, "v54") for k in arms] + [("v57", k) for k in ("axis", "rotated", "adaptive")]
    index = score.indices(p.frame, p.blocks)
    x, y = score.difference(index, len(p.blocks), arms["v57"], ref)
    start = np.arange(0, len(p.blocks), 6)
    gain = np.add.reduceat(x-y, start)
    n = np.add.reduceat(p.blocks.events.to_numpy(), start)
    leave_one_out = np.exp((gain.sum()-gain) / (n.sum()-n))
    return arms, pairs, dict(step_deg=resolution(p.name), min_leave_one_gain=leave_one_out.min(),
                             worst_omission_start=p.blocks.start.iloc[start[leave_one_out.argmin()]])


if __name__ == "__main__":
    score.main(candidates, __file__, (crossing.__file__,))
