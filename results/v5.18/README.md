# V5.18 · Extra time for catalog revisions did not rescue count calibration

The [frozen test](https://github.com/Player-i/earthquake-forecasting/commit/4b43b1c38597a1431767ca4e74af0421b84ac2ac)
compared daily V5.10 with its identical learned intensity scaled by
0.95. Both 28-day gains were below one and both paired 95% intervals
included one. The second calibration stream and separate assessment
sample also gave point estimates below one. No reliable benefit follows.

| Southern California M≥3 | 2025, 47 weeks | 2024, 15 weeks |
|---|---:|---:|
| Week end +1 day | 0.9877 (113 reports) | 0.9847 (41 reports) |
| Week end +28 days | 0.9953 (107 reports) | 0.9822 (42 reports) |
| Paired 95% interval at +28 days | 0.9632–1.0456 | 0.9612–1.0158 |
| Annual revision | 0.9953 | 0.9822 |
| Expected count, V5.10 / control | 96.49 / 111.27 | 33.97 / 38.52 |
| Second calibration at +28 days | 0.9919 | 0.9757 |
| Separate assessment at +28 days | 0.9944 | 0.9833 |
| V5.10 / unscaled at +28 days | 0.9987 | 0.9792 |

The earlier 2025 cutoff included nine IDs absent from the annual targets
and missed three annual IDs. Of 104 shared reports, 11 changed cells.
In 2024 the corresponding counts were one, two and six of 40. The
one-day cutoff shifted the paired log score difference by −0.887 nats
(−2.164 to +0.258) in 2025 and +0.120 (−0.267 to +0.500) in 2024
relative to annual labels. These are paired changes in total nats.

At +28 days all 149 IDs matched the annual targets on reporting day
and 0.001° cell. This establishes the same daily counts. Exact event
times and magnitudes could still differ. Removing the February 16 week
affected by V5.16's truncated release gave 0.9949 (0.9647–1.0462).
The [turnover audit](turnover.csv), [daily counts](counts.csv) and
[108 contrasts](summary.csv) include both policies, three label deadlines,
two controls and both numerical checks. Early means Sunday history held
fixed. Late means daily refresh. No zero-report draws were omitted.

## What this tests

Only the verification catalog changes. Historical forecast inputs remain
fixed. Both arms assign the same relative rate across times and reporting
cells each day, so those terms cancel exactly in their joint likelihood
ratio. The calculation retains the full regional exposure penalty even
on quiet days. A separate standard-library implementation reconstructed
all point ratios using Poisson probabilities. Annual estimates and bounds
also reproduced V5.16. The ratios are geometric gains per report.

This is an internal replication with new label deadlines on previously
examined periods, using archived calibration and assessment integrals.
It does not refit models or compare different spatial forecasts against
revised labels. Timestamps proxy publication, and adjacent sequences
limit what the two-week block intervals establish. V5.13 and V5.17
remain sealed. See the [V5.17 archive finding](../../forecast_v517/PREFLIGHT.md).

## Reproduce

Run the aggregate checks offline from the repository root.

```bash
python forecast_v518/independent.py
python -m forecast_v518.report
python -m pytest -q forecast_v517 forecast_v518
```

For a fresh target reconstruction, use the [SCEDC archive](https://github.com/SCEDC/SCEDC-catalogs)
with complete ancestry. A full clone avoids fetching blobs one by one.
Keep the temporary catalog outside the project. The runner checks
[verification trees and hashes](../../forecast_v518/verification.csv),
the [V5.16](../v5.16/README.md) input vintages, annual inputs since
2020, catalog footers and reused IDs. Inputs follow SCEDC
[10.7909/C3WD3xH1](https://doi.org/10.7909/C3WD3xH1).

```bash
out=$(mktemp -d)
git clone --no-checkout https://github.com/SCEDC/SCEDC-catalogs.git "$out/archive"
python -m forecast_v518.releases "$out/archive" "$out/replay"
python -m forecast_v518.report --folder "$out/replay" --write
python forecast_v518/independent.py --folder "$out/replay"
cmp "$out/replay/counts.csv" results/v5.18/counts.csv
cmp "$out/replay/turnover.csv" results/v5.18/turnover.csv
```
