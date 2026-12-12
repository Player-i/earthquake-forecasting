"""Reproduce Bletery & Nocquet's global stack from their per-earthquake data (data_byEQ)."""
import os as _os
REPO_ROOT = _os.environ.get("QUAKE_ROOT") or (_os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")) if "__file__" in globals() else _os.getcwd())
import sys, glob, os
import numpy as np

BYEQ = sys.argv[1]
L, nd, wd = 576, 288, 22


def paper_stats(stack):
    Nsma = L - wd
    N0 = Nsma - 24
    SMA = np.array([stack[i:i + wd].mean() for i in range(Nsma)])
    r = SMA[-1] / SMA[:N0].max()
    snr = SMA[-1] / SMA[:N0].std()
    n = int(Nsma - np.where(np.diff(SMA) <= 0)[0][-1] - 2)
    return r, snr, n


events = sorted(os.path.dirname(p) for p in glob.glob(f"{BYEQ}/*/dot_product_stack.txt"))
glob_stack, n_series, worst = np.zeros(L), 0, 0.0
for ev in events:
    codes = np.atleast_1d(np.genfromtxt(f"{ev}/station_list.txt", dtype=str, usecols=0))
    syn = np.atleast_2d(np.genfromtxt(f"{ev}/synthetics.txt"))
    st = np.zeros(L)
    for k, code in enumerate(codes):
        ts = np.genfromtxt(f"{ev}/TS_{code}.dat")
        e, n = ts[:, 7], ts[:, 8]
        e0, n0 = np.median(e[:nd]), np.median(n[:nd])
        sj2 = np.sum((e[:nd] - e0) ** 2) + np.sum((n[:nd] - n0) ** 2)
        st += ((e - e0) * syn[k, 0] + (n - n0) * syn[k, 1]) / sj2
    saved = np.genfromtxt(f"{ev}/dot_product_stack.txt")
    worst = max(worst, np.abs(st - saved).max() / np.abs(saved).max())
    glob_stack += st
    n_series += len(codes)
r, snr, n = paper_stats(glob_stack)
print(f"{len(events)} earthquakes, {n_series} station series")
print(f"recomputed vs saved per-earthquake stacks: max relative difference {worst:.1e}")
print(f"r = {r:.2f}   SNR = {snr:.2f}   rising points n = {n}")
np.save(REPO_ROOT + "/fastprecursor/realdata/paper_global_stack.npy", glob_stack)
