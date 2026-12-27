# V5.55: independently retrieved autumn weeks did not beat USGS

[Protocol and issues](https://github.com/Player-i/earthquake-forecasting/commit/c89081e1bba030c82768331b800178217d380dc7) · [Pinned verification hashes](https://github.com/Player-i/earthquake-forecasting/commit/31301bbbe681c56256cae1e83d319be327cc4a46) · [Full scores](summary.csv)

The per-sequence adaptive expert average lost to the original USGS
forecasts on this autumn sample and did not improve on V5.47.
The challenger gained on all quiet windows jointly but lost on the
only active window. Do not adopt this change.

| Reference | Joint ratio (paired 95%) | 98.333% lower endpoint |
|---|---:|---:|
| usgs | 0.9584 (0.8732–1.0434) | 0.8570 |
| half | 0.9700 (0.9176–1.0177) | 0.9083 |
| fixed_mix | 0.9999 (0.9997–1.0000) | 0.9997 |
| gate | 1.0279 (0.9938–1.0812) | 0.9938 |
| mixture | 0.9991 (0.9970–1.0005) | 0.9967 |
| nested | 1.0256 (0.9938–1.0749) | 0.9938 |
| no_discount | 1.0001 (1.0000–1.0001) | 1.0000 |
| persistent | 0.9874 (0.9613–1.0056) | 0.9578 |
| ungated | 1.0024 (0.9994–1.0069) | 0.9993 |
| unshrunk | 1.0001 (1.0000–1.0003) | 1.0000 |

The 15 verified weekly releases span seven groups, with earliest
forecast start October 12 14:00 UTC and latest end November 11 14:00 UTC
2026. All were publicly indexed 781 seconds or more before start.
Only one window reached M3 and it also reached M4. The ratio versus
USGS was 0.9584; active and quiet log differences were -1.175 and
+0.538 nats. Joint Brier increased from 0.1179 to 0.1314. The paired
interval covers parity. Perfect predictions could score at most
1.343× versus the original forecast probabilities on these windows.

The eleven weeks on six sequences outside the earlier pinned archive
had no M3+ hits. Their ratio was 1.022× (95% 0.995–1.054) versus USGS.
These were new time windows, but some sequences were studied earlier
in V5.24/42. The independently retrieved verification labels and
scalar recount agreed. The archive is revised after issuance, and
the internal pseudoissues reconstruct history from the real issue
catalog, so this supports neither live performance nor a large-event
skill claim.

## Reproduction

Set up the V5.23 pinned archive and use NumPy, pandas, SciPy, pytest,
curl, Python 3.12. Reproduce the issue screen with the official USGS
cache. Keep all raw responses external.

~~~bash
work=$(mktemp -d)
python -m forecast_v555.cohort "$data" "$work" "$work/screen.csv"
cmp "$work/screen.csv" results/v5.55/manifest.csv
python -m forecast_v555.study "$work" check
python -m pytest -q forecast_v555
~~~

Replay using original response bytes in work/targets/<update time>.
The pinned response SHA256 includes server timestamps; newly queried
responses can differ and must not replace the frozen evaluation.
Collect and record fresh response hashes only under a new protocol.
With the frozen responses present run

~~~bash
python -m forecast_v555.study "$work" verify
~~~
