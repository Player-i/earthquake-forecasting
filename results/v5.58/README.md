# V5.58 — marked component mixture fails on fresh October months

[Protocol and screen](https://github.com/Player-i/earthquake-forecasting/commit/0a1c68a5784cb1fd37b2f5a315689e98e9b4ddf4) · [Issue hash lock](https://github.com/Player-i/earthquake-forecasting/commit/8214616f748f32b9fcb9dcc5232e74c1ea4ed578) · [Retrieval-only correction](https://github.com/Player-i/earthquake-forecasting/commit/455c22b414f0b834b3ef5ed8156180a294c9ba3b) · [Verification response lock](https://github.com/Player-i/earthquake-forecasting/commit/0ca1fa53c3202aabb172ff3ee8d0498f91e4dc31) · [All scores](summary.csv)

The frozen candidate using separate mark-specific productivity and
background amplitudes did not improve the reference models. Do not
adopt this change. The primary joint ratio was 1.0060x versus issued
USGS, 0.9932x versus unchanged V5.47, and 0.8464x versus V5.29.

| Reference | Joint ratio (paired 95%) | Adjusted 98.333% lower endpoint |
| --- | ---: | ---: |
| usgs | 1.0060 (0.8038–1.1641) | 0.7469 |
| half | 0.9007 (0.6758–1.0572) | 0.5965 |
| always_local | 0.9974 (0.9689–1.0219) | 0.9621 |
| forced_mark_decay | 0.8422 (0.6155–1.0007) | 0.5372 |
| forced_mark_local | 1.0283 (1.0030–1.0657) | 0.9987 |
| gate | 1.0697 (0.8835–1.4446) | 0.8609 |
| mixture | 0.9932 (0.9727–1.0092) | 0.9673 |
| nested | 0.8464 (0.6179–1.0078) | 0.5398 |
| persistent | 1.0640 (0.8639–1.4541) | 0.8357 |
| slope | 0.8448 (0.6159–1.0052) | 0.5367 |
| split | 1.0622 (0.8592–1.4540) | 0.8308 |
| split_marks | 1.0124 (0.9922–1.0436) | 0.9894 |
| ungated | 1.0644 (0.8718–1.4454) | 0.8456 |

All 43 original monthly products passed the five-minute public index
lead requirement. There were three M3+ windows including one M4+
window, 43 mainshock/overlap groups, new target windows from October
3–10 starts to November 9 end, on previously studied mainshocks.
Against USGS the candidate had +0.3675 active and -0.1103 quiet nats;
joint Brier was 0.1971 versus 0.2421. The theoretical maximum
class-probability ratio on this particular cohort was 1.6534x.
The 1.3x target was not reached.

Unchanged V5.47 scored 1.0128x versus USGS (95% 0.8032–1.1792);
V5.29 scored 1.1885x (1.0618–1.3765). The forced-mark-decay ablation
scored 1.1945x (1.0675–1.3834), but lost 0.2990 active nats relative
to USGS. These are secondary diagnostics, not evidence for adopting a
post-hoc winner. No checked alternative reached 1.3x on this sample.
A further frozen test on truly new mainshocks and periods is needed.

All direct target queries required maturity and complete count
metadata. A retrieval-only correction was committed before scoring
after an explicit query cap caused the API to omit the count field;
the default cap retained both count agreement and truncation checks.
Two independently implemented recounts agreed. The target catalogs
are revised and issue indexing is a proxy for publication availability.
This is not a continuous-event likelihood or live-warning study.

## Reproduction
Use the immutable V5.23 archive, prior autumn issue metadata/technical
cache, original verified source pairs and target responses kept
outside Git. The frozen response hashes pin exactly the bytes used,
including server timestamps. A fresh query can return revised bytes
and cannot replace this experiment.
```bash
python -m forecast_v558.cohort "$data" "$autumn_raw" "$work/picks58.csv"
python -m forecast_v523.fetch "$work/picks58.csv" "$work/meta" "$work/idx58.csv"
python -m forecast_v523.download "$work/picks58.csv" "$work/raw" "$work/digest58.csv"
python -m forecast_v558.study "$data" "$work" "$autumn_raw" verify
python -m pytest -q forecast_v558
```
