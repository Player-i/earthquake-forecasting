# Reproduce the SCEDC temporal transfer

Use Linux with GCC and OpenMP, the repository's pinned requirements, and
the [V5.4 benchmark setup](../v5.4/REPRODUCE.md) through the EarthquakeNPP
checkout. Keep QUAKE_WORKDIR pointed to that workspace. The commands below
run from the repository root. The published runs used Python 3.13.5.

## Replay the ledgers offline

No catalogs, model fitting or waveform downloads are needed for the
following checks. The native benchmark libraries compile on first import.

```bash
python -m pytest -q forecast_v55 forecast_v56 forecast_v57 forecast_v58 forecast_v59 forecast_v510
python -m forecast_v55.verify
python -m forecast_v59.verify
python -m forecast_v510.verify
```

The last two commands compare the published sources and ledgers against
their manifests, reproduce the score differences and paired intervals,
and check the constant scale identity. They reconcile both learned
trajectories to earlier control mass and observations, reconstruct the
score changes from those paths, and require the shared forecast scores
to agree between versions. Re-estimating the Monte Carlo errors requires
the full run. The tests include a synthetic case where the last block
has no reports.

## Refit and score the later years

```bash
out=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2
python -m forecast_v59.run --archive "$out/annual" --output "$out/transfer"
python -m forecast_v510.run --archive "$out/annual" --output "$out/calibrated"
python -m forecast_v510.plot > "$out/published-factors.svg"
```

The plot command uses the published state ledger. Use a fresh output
directory and append `--tasks SCEDC_30` to either runner for the smallest
single-task check. Each runner verifies the original 33 benchmark inputs
and the six annual SCEDC files. It downloads a missing annual file from
the exact revision recorded in the [manifest](../../forecast_v54/releases.csv).
For offline computation, pre-populate the archive directory with those
six files named `<revision>-<year>.catalog`.

The published calculation reused the original V5.4 training rows and
both baseline fits. It trained the individual learners in parallel,
retained those models locally and generated all later predictions in
batches. The assessment rows precede the two extra streams, which never
enter model fitting. V5.9 and V5.10 share the same predictions on those
assessment rows. The CLI refits the same recipe from the source catalogs.
Thread counts, hardware and floating-point reductions can affect tree
splits. Compare per-task log likelihood differences and training offsets.

## Data credits and interpretation

The benchmark and release panels use the [EarthquakeNPP repository](https://github.com/ss15859/EarthquakeNPP),
[Southern California Earthquake Data Center](https://doi.org/10.7909/C3WD3xH1)
and [Southern California Seismic Network](https://doi.org/10.7914/SN/CI).
Only aggregate scores, update factors and reproducibility information
are stored with these experiments.

The annual revisions are snapshots from the end of January following
each origin year. We give the model the revised reports at their origin
times. Real reports arrive later and can change. Earlier release studies
have also examined portions of this period. No run here simulates a warning
or establishes prospective forecast performance.
