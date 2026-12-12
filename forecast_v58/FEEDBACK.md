# Regional feedback from earlier reports

This secondary V5.8 experiment asks whether recent reports indicate a
persistent error in the regional rate. It uses the frozen V5.4 forecast.
The same retrospective panels have informed several earlier experiments.

## What the residual measures

Let $b_c(t)$ be the regional ETAS intensity integrated over reporting cell
$c$ intersected with the task polygon. Let $g_c(t)>0$ be the V5.4 multiplier
at the canonical cell center, given strictly earlier history. The forecast
intensity for that cell is $g_c(t)b_c(t)$. Over a completed window $W$ define

$$
w_i = 1/g_{c_i}(t_i),\qquad S=\sum_{i\in W} w_i,\qquad
Q=\sum_{i\in W}w_i^2,\qquad E=\int_W\sum_c b_c(t)\,dt.
$$

Under the forecast model, the conditional mean increment of the weighted
count is $\sum_c (1/g_c)g_c b_c\,dt=\sum_c b_c\,dt$. Thus $S-E$ is a
martingale increment under the usual integrability conditions. It is the
score at zero for the additive perturbation $(g_c+\theta)b_c$. For a common
rate multiplier $r$ on the actual intensity relative to V5.4, its drift is
$(r-1)\sum_c b_c\,dt$. Exposure depends on earlier events. Conditioning on
the whole realized exposure path need not preserve this mean identity.

Location errors can generate a signal even with a correct regional count.
For example, two cells with ETAS exposures $(4,4)$ and fixed multipliers
$(0.5,2)$ have forecast counts $(2,8)$. Those counts give $S=8$. Swapping
them gives $S=17$ while the total remains ten. The ordinary score for a
multiplicative rate change would use the actual V5.4 exposure.

## Fixed update

Hold the factor at one for the first 60 test days. At midnight on test day
$d$ thereafter, use $[d-30,d)$ for the recent rule and $[d-60,d-30)$
for the stale comparison. The calendar starts 60 days before the test, so
the test begins at index 60. Only completed test days can supply weighted
reports. Count every tied report using its own forecast from before the tie.
Use the same factor for every cell and query on day $d$.

$$
D=\begin{cases}
\max(1,Q/S) & S>0,\\
1 & S=0,
\end{cases}
\qquad
f_d=\operatorname{clip}\left(\frac{S+20D}{E+20D},0.8,1.25\right).
$$

For a simple point process, the predictable variance increment of the
residual under the model is $\sum_c b_c/g_c\,dt$. The observed squared
weights motivate $D$ as a variance adjustment. Tied reports and dependence
limit that interpretation. The shrinkage is a heuristic. When $S>0$,
$S/D\le S^2/Q\le N$, where $N$ counts reports in the window. One dominant
weight drives the factor toward 1.05 at fixed exposure. Quiet windows retain
their full count penalty. The implementation rescales the sums together to
avoid squaring large reciprocals and clips only the final factor.

The raw-count control sets all $w_i=1$ with the same timing and clipping.
It recovers the weighted rule when every $g_i=1$. Compare to unchanged
V5.4, raw counts and stale feedback using the paired full likelihood,
including control contributions on days without reports.

## Numerical and causal limits

Use the daily regional ETAS integral from the frozen model and the recovered
catalog as available immediately under the benchmark convention. The
cell argument requires a constant multiplier within each clipped cell.
The implementation approximates the integral with an interpolated time
integral and fixed samples for regional boundary fractions. These can differ
slightly from the spherical cell quadrature. The benchmark's separate
evaluation controls depend on the full test period. They contribute only to
scoring. Their locations, sampling weights, multipliers and block scores
never update the state.
