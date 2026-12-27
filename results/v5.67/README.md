# V5.67 · A weekly gain concentrated in quiet decisions

[Protocol and prediction lock](https://github.com/Player-i/earthquake-forecasting/commit/ad30857a558b2391bad238ee18bb53e18c62571c) · [All contrasts](summary.csv) · [Monthly availability](monthly.json)

**Failed the gate.** V5.29 won 49 of 65 comparisons with USGS on
the three-category weekly maximum. Gains are geometric likelihood
ratios per original seven-day decision, with paired 95% intervals.

| Reference | V5.29 gain | Interval |
|---|---:|---:|
| Issued Reasenberg–Jones | 1.0586 | 1.0241–1.0935 |
| V5.41 mixture | 1.0122 | 1.0043–1.0260 |
| Half reporting adjustment | 1.0297 | 1.0176–1.0422 |
| Full reporting adjustment, diagnostic | 1.0124 | 0.9964–1.0384 |

The two M3-to-below-M4 weeks cost 0.6690 nats versus USGS. The
63 quiet weeks added 4.3708 nats. There were no M4 hits. The
adjusted lower bound against USGS was 1.0151. Even perfect class
predictions could yield at most 1.1138× on these realized labels.
In the 47 weeks with Mcat at most 3.95 the binary M4 ratio was
1.0006. No eligible issue had Mcat at most 2.95. The proxy uses
only original USGS probabilities and Mcat. Its competitive result
makes incomplete reporting a plausible confounder without proving it.

All 5,019 candidate 30-day windows across 152 sequences in the pinned
archive collided with earlier reservations under the calendar, geometry,
maturity and update filters as of December 21, 2026 at 12 UTC.
That motivated a separate weekly test. One of 66 weekly issues was
indexed too late. The other leads exceeded 318 seconds. Starts ran
from December 18, 2024 through June 20, 2026. Forty-five issues had
105 days of history. This is a transfer to disjoint cells, on familiar
sequences. Prior release histories may cover activity in 48 of 65
windows. All model inputs came from the original releases.

## Reproduce

Use the [V5.23 archive setup](../v5.23/README.md), Python 3.12,
NumPy, SciPy, pandas, curl and pytest. Keep caches outside Git.

~~~bash
w67=$(mktemp -d)
python -m forecast_v567.monthly "$data" > "$w67/monthly.json"
cmp "$w67/monthly.json" results/v5.67/monthly.json
python -m forecast_v567.cohort "$data" "$w67/screen.csv"
cmp "$w67/screen.csv" results/v5.67/screen.csv
python -m forecast_v523.fetch "$w67/screen.csv" "$w67/meta" "$w67/idx.csv"
python -m forecast_v523.download "$w67/screen.csv" "$w67/raw" "$w67/digest.csv"
python -m forecast_v567.study "$data" "$w67" verify
python -m forecast_v567.audit 67 "$data" "$w67" --score
OAF_ARCHIVE="$data" python -m pytest -q --import-mode=importlib forecast_v567
~~~
