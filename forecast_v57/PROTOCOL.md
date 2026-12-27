# Do source directions improve the forecast?

Freeze these choices before scoring. Diffusion MRI can recover several fiber
orientations within one voxel ([Tournier et al., 2008](https://pubmed.ncbi.nlm.nih.gov/18583153/)).
That motivates a simple angular test for earthquake reports. With equal
activity on two perpendicular lines, a covariance ellipse can look circular.
The second angular harmonic then cancels while the fourth reinforces both
lines. A single straight line also produces a strong fourth harmonic.
A positive score would indicate useful angular structure. It could not
establish fault crossings or a triggering mechanism.

## Estimate directions before each possible source

For source $i$ take the 32 nearest reports with times strictly earlier than
its own. Use the V5 geometry search on spherical chord distance. From those
32 keep offsets from 0.2 through 10 km, without replacing dropped reports.
Use local east and north coordinates at the source latitude, Earth radius
6378.1 km, for both historical bearings $\theta_{ij}$ and source-to-query
bearings $\phi_i$. With $n_i$ retained reports compute

$$
a_{ik}=\frac{\sum_j \exp(\mathrm{i} k\theta_{ij})}{n_i+8},
\qquad k\in\{2,4\}.
$$

The eight pseudo-observations have zero directional preference. Tied reports
cannot shape one another's directions. Later reports never revise these axes.

## Evaluate at each canonical reporting cell

Take the last 96 regional sources strictly before the query. Use the
[V5.4 isotropic proxy](../forecast_v54/features.py) for weights $w_i$,
including its query-latitude distance convention, magnitude-dependent
variance, productivity, age decay and 60/30/10 mixture. For source-plane
distance $r_i$ in km use

$$
A_k = \frac{\sum_{i:r_i\ge d} w_i
\frac{r_i^2}{r_i^2+0.2^2}
\operatorname{Re}\!\left(a_{ik}\exp(-\mathrm{i} k\phi_i)\right)}
{10^{-24}+\sum_i w_i}.
$$

Set $d=0.2$ km. Short query offsets have zero directional contribution.
Keeping their isotropic mass in the denominator prevents distant sources
from inheriting their weight. Missing history gives zero correction. Only
query time and cell coordinates enter this rule. It cannot use the target
flag, event ID, realized future activity or evaluation controls for fitting.

## Paired comparisons

Apply linear factors to V5.4 with the same settings across all seven panels.
The cap of 32 neighbors implies $|A_k|\le 0.8$ and factors in $[0.68,1.32]$.

| Arm | Intensity factor | Question |
| --- | --- | --- |
| Two harmonics | $1+0.25A_2+0.15A_4$ | Does the spatial correction improve V5.4? |
| Second only | $1+0.25A_2$ | Does the fourth add anything? |
| Rotated fourth | $1+0.25A_2-0.15A_4$ | Does rotating only the fourth component by 45° hurt? |
| Wider exclusion | Two harmonics with $d=0.5$ km on both legs | Does the gain survive excluding short offsets? |

In the wider exclusion repeat the history filter and query threshold. Keep
the smooth 0.2 km attenuation and all other settings fixed. Report the
0.001° and 0.0001° tasks separately because coordinate rounding can create
artificial fourfold patterns. Do not select an arm or a threshold per task.

Compare to the unchanged forecast and check the two-harmonic arm against
the second-only and rotated-fourth controls. Use the [paired V5.5 scoring
procedure](../forecast_v55/PROTOCOL.md) including integrated exposure,
Monte Carlo error and 30- and 180-day block intervals. Angular averages on
an isolated ring do not guarantee a conserved regional forecast count.
These overlapping historical tasks have already informed model development.

## V5.7 decision

V5.6 showed that reweighting the current arms cannot reach the research
target on these panels. Add the spatial information only. Keep the V5.4
reference and disable the V5.5 and V5.6 changes. The two-harmonic arm
is primary. Require the same screen as V5.6 for independent replication.
Also inspect the weakest result after deleting one aligned group of six
30-day blocks per task to identify gains that depend on a single period.
