"""Use V5.29 for weekly activity and V3 for the conditional maximum magnitude.

Issued counts constrain local productivity. Given an M3+ week, the V3
ETAS ratio retains the learned magnitude correction and the contribution
of triggered descendants to the chance of at least one M4+ event.
"""

import numpy as np


def propose(x, p):
    activity, v3, v4 = x[["v5293", "v33", "v34"]].to_numpy(float).T
    conditional = np.divide(v4, v3, out=np.zeros_like(v4), where=v3 > 0)
    return np.column_stack((activity, activity * np.clip(conditional, 0., 1.)))
