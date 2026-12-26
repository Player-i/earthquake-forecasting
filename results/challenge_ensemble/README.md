# Can a changing mix of the archived rivals catch V5.10?

Even with hindsight, picking the highest scoring rival separately in
every block left V5.10 ahead by **37.82%, 36.45% and 27.10%** in
geometric likelihood per report across Southern California from
January 2020 through November 2026. At M3.0 the best rival in each
block beat V5.10 in **17 of 86 blocks**. The largest loss was
6.38 nats over 18 reports from 6 October through 4 November 2024.

These are retrospective comparisons on the existing SCEDC reports.
They quantify the value of switching among these forecasts at these
block boundaries. A different model, a mixture of event intensities,
or a different location could yield a different ranking.

## All 86 blocks

Each percentage compares V5.10 with the column's rival. The final
column counts strict V5.10 wins against the hindsight block winner.
There were no ties. M3.0 appears twice to isolate the effect of adding
both versions of Deep-STPP to the six ETAS forecasts.

| Threshold | Rivals | Reports | Best single | Fixed share | Bayes | Best constant blend | Hindsight switching | Wins |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M2.0 | 6 | 9,159 | 41.14% | 38.96% | 41.16% | 38.42% | 37.82% | 86/86 |
| M2.5 | 6 | 3,506 | 40.31% | 38.98% | 40.38% | 38.00% | 36.45% | 85/86 |
| M3.0 | 6 | 1,219 | 31.97% | 32.75% | 32.17% | 31.58% | 27.13% | 69/86 |
| M3.0 | 8 | 1,219 | 31.97% | 32.84% | 32.20% | 31.58% | 27.10% | 69/86 |

The second V5.10 calibration stream gave 37.84%, 36.50% and 27.10%
against hindsight switching at M2.0, M2.5 and M3.0 with the largest
available pool. The win counts were unchanged.

## January through November 2026

Online mixtures carried their prior weights forward from 2025.

| Threshold | Rivals | Reports | Best single | Fixed share | Best constant blend | Hindsight switching | Wins |
|---|---:|---:|---:|---:|---:|---:|---:|
| M2.0 | 6 | 1,108 | 44.79% | 41.86% | 40.66% | 39.41% | 12/12 |
| M2.5 | 6 | 432 | 34.87% | 33.93% | 32.40% | 29.53% | 12/12 |
| M3.0 | 8 | 169 | 24.42% | 24.98% | 23.38% | 20.08% | 10/12 |

The [full table](summary.csv) includes both calibration streams and
all four windows, including 2020–25 and November 2026 alone. The
[block ledger](blocks.csv) records the fixed-share weights before
each block, both online scores, the best rival and both V5.10 scores.
The two quiet M3.0 blocks and one quiet M2.5 block contribute exposure
charges. The last two days of 2025 and the last four days of October
2026 each count as a separate block. Most blocks last 30 days.

## What the bounds mean

Let $x_{ti}$ be the archived conditional joint log likelihood of the
entire block $t$ under rival $i$, including its expected count charge.
With $K$ rivals and simplex weights $w_t$, the mixture scores

$$
s_t=\log\sum_i w_{ti}\exp(x_{ti}).
$$

This corresponds to drawing one model for a block, allowing that
model's within-block history updates, and marginalizing the draw.
The component forecasts keep their own observed-history states. The
fixed-share rule starts uniformly in January 2020 and uses only completed
blocks to change weights. With $a=1/12$ its update is

$$
w_{t+1,i}=(1-a)w_{ti}\exp(x_{ti}-s_t)+a/K.
$$

Bayes uses $a=0$. Both rules are computed across the whole chronology
before taking window totals. For $N$ reports the reported percentage
is $100[\exp((L_{V5.10}-L_{rival})/N)-1]$. A positive value favors V5.10. It measures relative likelihood per report.

Three hindsight calculations use the outcomes in each window.

1. The best single forecast maximizes the sum of one rival's scores.
2. The best constant blend maximizes $F(w)=\sum_t s_t(w)$ over one
   fixed weight vector. A numerical search supplies a feasible witness.
3. For every blend, $s_t\leq\max_i x_{ti}$ because weights are nonnegative
   and sum to one. The sum of these maxima bounds every sequence of
   such blends, even if the weights depend on the answers. The maximizing
   sequence is a diagnostic, unavailable at forecast time.

For the second calculation, concavity gives
$F(u)\leq F(w)+\nabla F(w)\cdot(u-w)$ for any feasible $u$.
The gradient satisfies $\nabla F(w)\cdot w=B$, the number of blocks.
Thus the optimum lies in the interval

$$
\left[F(w),\ F(w)+\max_i\sum_t\frac{\exp(x_{ti})}
{\sum_j w_j\exp(x_{tj})}-B\right].
$$

The [certificate](../../challenge_ensemble/bounds.py) checks the exact
simplex sum using rational arithmetic. It recomputes this interval with
directed 44-digit decimal arithmetic, enclosing each correctly rounded
exponential and logarithm between its adjacent representable values.
It also caps the upper endpoint by the hindsight switching score.
Every archived interval is narrower than $10^{-9}$ **total nats**.
The table uses the upper endpoint of the rival score before rounding.
This is a numerical guarantee on the stored decimal scores. It does
not cover error in upstream integrations, estimation, reporting delays
or selection of the benchmark.

## Reproduce offline

From the repository root, run with Python 3.12 or 3.13. No third-party
packages, downloads or model weights are required.

```sh
python -m challenge_ensemble.replay
python -m unittest -v challenge_ensemble.test_ensemble
```

The replay checks the SHA-256 digests of the [historical ETAS scores](../v5.10/comparison/blocks.csv),
[2026 continuation](../forecast_external/transfer/blocks.csv) and
[Deep-STPP comparison](../forecast_external/deep/blocks.csv), then
regenerates both CSV files and compares every byte. Use
`python -m challenge_ensemble.replay --write /tmp/new-scedc-ensemble`
to export a new copy into a directory that does not yet exist.
The tests check every archived witness without fitting, recover
zero-share scores through a separate marginal-likelihood identity, and
compare a toy fixed-share run against explicit enumeration of every
possible switching path.

The [plan](../../challenge_ensemble/PROTOCOL.md) was fixed after the
original scores were available. These overlapping panels share revised
reports treated as available at origin time. This checks arithmetic
on the archived scores and adds retrospective competitors. It supplies
no independent observations or prospective forecast record.
