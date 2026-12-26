# V5.46 · Does completeness-specific M4 thinning help the persistent rate?

V5.45 lost to the V5.38 persistent model on the day-70 month panel.
Return to that two-rate model and test whether a stronger completeness
adjustment for persistent events improves the M4 share. Follow the
[shared V5.44 protocol](../forecast_v544/PROTOCOL.md) for all scoring,
uncertainty and advancement rules. Lock the original products in Git
before scoring. The ordered day-112 screen contains 76 monthly issues
with SHA-256
52b9ef275af487d5b59f22f0a9fea741d206b62f578d16ff61d70955ae598c97.

## Candidate

Use only the pre-cutoff product history and retain V5.38's M3 process.
Assume a unit Gutenberg–Richter slope and a sharp reporting threshold
as a working model for the persistent component. Write g as
10^(clip(Mc,3,4)−4), the implied fraction of recorded M3+ events
reaching M4+. With n and n4 issued M3+ and M4+ counts, keep the
declining fraction qA=(n4+0.1+g)/(n+2). For the persistent term use
qB=(n4+2g)/(n+2). Each estimate shrinks the same pooled empirical
fraction with two pseudo-reports. These are fixed plug-in estimates.
The catalog counts do not identify separate component magnitudes.

Integrate the declining and constant rates over the exact original
window using their own thinning factors, then average over posterior
assignments of the observed times. No within-window updates or tuning.
The correction may overstate M4 risk if events below Mc remain widely
recorded. It vanishes at Mc at or below 3.

The persistent control uses qA for both terms. The both ablation uses
qB for both, isolating the consequence of changing the declining rate
as well. Compare also to V5.45 (slope), V5.29, ungated V5.41, gated
V5.43, the half-USGS blend and issued USGS. Report the M4 comparison
against the persistent control as the mechanism check, keeping the
joint score as primary. Keep V5.43's nine 48-hour releases sealed.
