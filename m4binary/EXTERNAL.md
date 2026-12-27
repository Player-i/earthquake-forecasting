# Verify another panel offline

Use the [fixed protocol](PROTOCOL.md) and [local SCEDC transfer setup](../oaf/README.md).
Use trusted checkpoints and the pinned V5.23 `files/data` directory as `$DATA`.
Only `versions_qc.csv.gz` from that archive is needed. The two steps require
the old and new model locks. Neither step downloads data or publishes forecasts.

## 1. Register the complete batch

Choose the cohort before reviewing any outcomes or USGS probabilities.
Include every qualifying new mainshock in the chosen period. Keep reserved
panels out. Select the earliest qualifying US release per mainshock. Verify
its public index clock, both issued weekly bins, the unfilled circular region,
catalog, aliases and original product hashes against the source records.
Do not substitute a later release if verification fails.

```sh
python -m m4binary.external freeze "$DATA" issues.csv releases.csv frozen.json --workers 1
```

Use [issues.csv](../results/oaf/issues.csv) without `split`. Times are epoch
milliseconds except `age` and `start` in days and `lead` in seconds. Distances
are km. Use the following header for `releases.csv`.

```csv
id,vid,source,code,update,index_time,t0,forecast_sha256,data_sha256,aliases,first_verified
```

Use `id/update` as `vid`, source `us`, product code, and lowercase SHA-256
digests of the original forecast and technical data JSON files. List **all**
known mainshock aliases separated by spaces, including ID and code. Set
`first_verified` to 1 only after the checks above.

The command rejects IDs and aliases reserved for V5.43 and V5.66 and
starts in the V5.25 calendar (Dec 18, 2026 through Mar 31, 2027 UTC).
Screen for other reserved and intersecting cells before importing any
batch. The command rejects alias reuse against the supplied batch, old manifests
and all archived versions. It checks overlap against 199 previous weekly
cells including the embargo. Catalog cutoffs must follow or equal the last
development training eligibility time. It registers both models on every
row and flags activity by `n3 >= 1`. Record the printed SHA-256 separately
before accessing verification. The local clock and hash alone cannot prove
prospective issuance. Preserve an independent timestamp for such a claim.

## 2. Score once all registered weeks are mature

```sh
python -m m4binary.external score frozen.json "$SHA256" controls.csv labels.csv report.json
```

Use the saved digest from step 1. Supply one row per registered issue in
**each** file, including inactive issues. Copy the exact release identity,
half-open week and bounds from independently matched records. Use these
headers.

```csv
id,vid,t0,t1,reg_lat,reg_lon,radius,min_depth,max_depth,forecast_sha256,kind,label,p3,p4
```

```csv
id,vid,t0,t1,reg_lat,reg_lon,radius,min_depth,max_depth,extract_ms,comcat_sha256,complete,verified,aliases_excluded,cutoff,y4
```

Use `issued` and `1 Week` for kind and label. Supply the original weekly
USGS probabilities as fractions with `0 <= p4 <= p3 <= 1`. Supply the ComCat
extraction start at least 28 days after week end and hash of the response.
Verify complete time and spatial coverage independently,
exclude the mainshock and its aliases, and set all three flags to 1. Set
`cutoff` to 3.95 and `y4` to 1 for any qualifying earthquake within the
issued circle (111.12 km per degree), inclusive depth limits and `[t0,t1)`,
else 0. A missing response must never become a zero.

The report compares both forecasts against USGS on **all active weeks**.
A gain of 1.30 means a 30% increase in geometric mean probability assigned
to the observed binary outcome. The paired 95% bootstrap resamples whole
groups of overlapping weeks and circles. With only one group the interval
is unavailable. Small samples can yield unstable intervals.

The checks depend on verified CSV exports. They cannot establish source
authenticity, completeness outside the batch, aliases missing from all
supplied records or independence across separate runs. Use new output paths.
