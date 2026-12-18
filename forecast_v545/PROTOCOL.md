# V5.45 · Does allowing the late decay to flatten improve a monthly forecast?

The day-35 gate lost to V5.29. Test a change in decay shape without an
additive background. Keep all [V5.44 shared rules](../forecast_v544/PROTOCOL.md)
for screening, release locks, inference and advancement. Evaluate the
day-70 reservation of 96 one-month USGS products, each spanning 30 days.
The SHA-256 of the ordered pre-index screen is
d456e0b210d2d7a0af96bbf1f92d0436daf0dede48456982eb5e20e67e806c1a.

For observed age d and published duration L in days, fix the knot at
k = d−L. Use a Poisson intensity A f(t) with Gamma(shape 0.25, rate 2)
prior on A. Up to k, f(t) = 1/(t+0.05). After k use the continuous
extension (k+0.05)^(p−1)/(t+0.05)^p with p equal to 0, 1 or 2 and
prior probabilities 0.25, 0.5 and 0.25. Early reports inform productivity.
Late reports can distinguish persistent activity from faster decay.

Given n issued M3+ observations, integrate f on [0,d] to get H and
on the original target window to get F. Weight each branch by its prior
times the product of f at the report times divided by (2+H)^(n+0.25).
Normalize and average 1−(1+qF/(2+H))^(−n−0.25) with q=1 for M3 and
the fixed V5.29 fraction for M4. No observations or exposure in the
cutoff gap enter the fit. No parameters learned from assessment labels.

The no_flat ablation drops p=0 and renormalizes. The p=1 branch alone
is V5.29. Other matched controls extend V5.38, V5.41 and V5.43 to the
same original duration, plus a half-USGS blend. The one-month target
is separate from all weekly comparisons. Keep the V5.43 study sealed.
