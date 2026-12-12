# What the ST-NKF archive supports

We read the original event-level neural scores from
[Zhan and colleagues' archive](https://github.com/zhancx-edu/NeuralKernelFunction/tree/febc15aefc316cf128ea217bbd60321c88fbaab1/csv)
for their [ST-NKF study](https://doi.org/10.1029/2025JH001110).
The SCEDC files support a retrospective comparison on the archived reports.
The archive does not supply the fitted neural weights or identify a matching
seed in the run log. The check below verifies the saved evaluation, without
running or modifying the authors' code.

| Threshold | Test reports | Archived mean joint score | Three run-log means |
|---|---:|---:|---|
| M2.0 | 13,071 | −5.05966 | −5.07567, −5.08232, −5.06249 |
| M2.5 | 5,000 | −5.51495 | −5.51914, −5.53905, −5.55589 |
| M3.0 | 1,898 | −5.93691 | −5.99177, −5.99358, −5.92782 |

All values are nats per event. Each CSV mean differs from all three
[logged means](https://github.com/zhancx-edu/NeuralKernelFunction/blob/febc15aefc316cf128ea217bbd60321c88fbaab1/ll_seismic_model.log).
Only the event-level CSVs pair observations with scores. The current
empirical ETAS files and newer jittered catalogs differ from the neural
files. Substituting those coordinates or attaching a seed label would
break provenance.

## Reproduce the input audit

Run these commands from the earthquake-forecasting repository with its
Python environment active. Only pandas and NumPy are needed for this audit.

```bash
nkf="$(mktemp -d)"
git clone https://github.com/zhancx-edu/NeuralKernelFunction.git "$nkf"
git -C "$nkf" checkout --detach febc15aefc316cf128ea217bbd60321c88fbaab1
python -m forecast_external.st_audit "$nkf"
```

The audit checks SHA-256 digests, ordered splits, strict event times,
threshold nesting, locations and the likelihood identities. It prints
the scores, the exact integration endpoints in days since 1970, and a
comparison with the later unperturbed SCEDC catalog. No scored event
falls outside the inclusive rectangle 32–37° N and 122–114° W. Earlier
history includes five, three and three outside points, respectively.

## Scoring conventions

The [model source](https://github.com/zhancx-edu/NeuralKernelFunction/blob/febc15aefc316cf128ea217bbd60321c88fbaab1/models.py)
and [interval builder](https://github.com/zhancx-edu/NeuralKernelFunction/blob/febc15aefc316cf128ea217bbd60321c88fbaab1/utils.py)
indicate a point density per day per projected square kilometre.
Each test contribution equals the log event intensity minus the integrated
expected number since the preceding event. Contributions begin at the last
validation event and end at the last test event. There is no final
quiet-period charge. The observed scores satisfy both
`logli_ts = loglam_ts − intlam` and `logli_ts = logli_t + logli_s` within
0.000003 nats. We keep two slightly negative M2.0 integrals as archived
(magnitudes below 0.001).

The neural model uses the most recent 12,373, 4,242 or 1,142 earthquakes
at M2.0, M2.5 or M3.0. The implementation charges for triggering over the
plane and for background within a quadrilateral. A model that charges only
for triggering inside the region has a scoring advantage at the boundaries.
Scores from different spatial integration conventions require a sensitivity
analysis. The quoted neural scores cannot be converted to clipped-cell
likelihoods from event rows alone.

All three neural catalogs use the same azimuthal equidistant projection
with a 6,371 km sphere centered at 34.1554137692° N, 117.0206074426° W.
The first axis points north and the second east. We verify the archived
geographic coordinates against the projected positions within 1 mm.
For a spherical density on that sphere the conversion to projected density
is multiplication by sin(c)/c, where c is the central angle in radians.

## Earlier coordinates and later repeats

The archive appears to contain location offsets informed by later reports.
We compared records in the archived M2.0 neural CSV with the repository's
[later SCEDC catalog](https://github.com/zhancx-edu/NeuralKernelFunction/blob/febc15aefc316cf128ea217bbd60321c88fbaab1/Datasets/SCEDC/SCEDC_catalog.csv).
We matched unique timestamp strings and equal magnitudes because the event
identifiers differ. We classified a site using the later catalog's original
coordinates before applying any magnitude subset.

Among pre-2014 sites that appeared once before 2014 and again during
2014–2019, **434 of 437** matched earlier events had changed coordinates.
Among sites unique throughout the later catalog, **3 of 95,841** did.
At M3.0 the corresponding counts were 41 of 41 and 1 of 9,519.
This is strong evidence of preprocessing dependent on future events.
The different catalog revisions prevent attribution of every shift.
Both sides of the replay share this limitation. Prospective performance
must be measured with inputs available at each forecast origin.
