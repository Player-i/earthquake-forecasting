# V5.68 · The later weekly gain disappears against a reporting adjustment

[Protocol and predictions](https://github.com/Player-i/earthquake-forecasting/commit/ad30857a558b2391bad238ee18bb53e18c62571c) · [Target lock](https://github.com/Player-i/earthquake-forecasting/commit/ccea3b43533199f923008fc60b3a798f62c13b93) · [All scores](summary.csv) · [Boundary sensitivity](sensitivity.csv)

**Failed the validation criterion.** V5.29 won 36 of 48 weekly decisions
against issued USGS, with a total gain of 2.5435 nats. All 48 were
below the M3 reporting threshold. This test can only evaluate how
much probability the forecasts placed on quiet weeks.

| Reference | V5.29 ratio per week | Paired 95% |
|---|---:|---:|
| Original USGS Reasenberg–Jones | 1.0544 | 1.0318–1.0810 |
| V5.41 mixture | 1.0081 | 1.0042–1.0131 |
| Half reporting adjustment | 1.0253 | 1.0144–1.0380 |
| Full reporting adjustment, diagnostic | 0.9993 | 0.9950–1.0036 |

The full adjustment uses only published USGS bins, shifted to at
least Mcat. Matching that control is consistent with a reporting
effect. Mcat is not a measured probability of detection. This check
cannot distinguish missing earthquakes from genuinely quiet windows.
Only two weeks had Mcat at or below 2.95. The M4-only ratio was
1.0019 on 38 weeks with Mcat at or below 3.95. No M4 hit occurred.
The adjusted lower endpoint versus USGS was 1.0280. Even a perfect
classifier could score only 1.0688× on the observed classes.

Original starts ran September 23 through November 1, 2026. All index
leads exceeded 322 seconds. Removing four possible prior retrieval
boundary contacts left 1.0533× (1.0297–1.0820) against USGS.
Targets were disjoint, but earlier research histories may have
included activity in 15 of the 48 windows. Five IDs recur from
V5.67. All mainshocks had been studied previously. Do not pool.

The standalone verifier reproduced the prediction hashes, class
counts and all seven joint ratios with intervals in each panel.
It uses separate integration and geometry code on shared data.
This is an implementation check, not external validation.

## Replay

Use the [V5.67 setup](../v5.67/README.md). Fresh requests must agree
with the committed target digests. Stop on drift.

~~~bash
w68=$(mktemp -d)
python -m forecast_v568.cohort "$data" "$w68/raw" "$w68/screen.csv"
cmp "$w68/screen.csv" results/v5.68/screen.csv
python -m forecast_v523.fetch "$w68/screen.csv" "$w68/meta" "$w68/idx.csv"
python -m forecast_v523.download "$w68/screen.csv" "$w68/raw" "$w68/digest.csv"
python -m forecast_v568.study "$data" "$w68" collect
python -m forecast_v568.study "$data" "$w68" verify
python -m forecast_v567.audit 68 "$data" "$w68" --score
python -m forecast_v568.exposure "$data"
OAF_ARCHIVE="$data" OAF_AUTUMN_RAW="$w68/raw" python -m pytest -q --import-mode=importlib forecast_v568
~~~
