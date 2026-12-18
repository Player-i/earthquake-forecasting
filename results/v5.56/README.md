# V5.56 — productivity regime mixture fails the adoption gate

[Protocol, screen and manifest](https://github.com/Player-i/earthquake-forecasting/commit/0fcb8142094fba886327cc2a51ef9feb6d3ffc93) · [Full scores](summary.csv)

The fixed posterior model average over productivity shifts, blended
equally with V5.47, gained against issued USGS but did not improve the
unchanged V5.47 mixture or V5.29 nested reference. The candidate lost
on active windows. Do not adopt it; neither the adoption gate nor the
1.3× point target was met.

| Reference | Joint ratio (paired 95%) | Adjusted 98.333% lower endpoint |
| --- | ---: | ---: |
| usgs | 1.0493 (1.0073–1.0937) | 0.9981 |
| half | 1.0133 (0.9914–1.0354) | 0.9864 |
| fixed_regime | 0.9823 (0.9596–0.9998) | 0.9538 |
| gate | 0.9874 (0.9714–0.9987) | 0.9677 |
| mixture | 0.9923 (0.9762–1.0030) | 0.9722 |
| nested | 0.9867 (0.9706–0.9994) | 0.9665 |
| persistent | 0.9905 (0.9714–1.0053) | 0.9664 |
| regime | 1.0125 (0.9971–1.0392) | 0.9963 |
| regime_down | 1.0358 (0.9772–1.1159) | 0.9711 |
| regime_up | 0.9896 (0.9157–1.0597) | 0.9006 |
| ungated | 0.9884 (0.9719–1.0000) | 0.9684 |

The 66 preregistered historical weekly releases produced 60 primary
decisions (60 sequences) after the five-minute lead requirement, with
three M3+ and two M4+ windows. Active and quiet log differences against
USGS were -0.855 and +3.740 nats. Joint Brier improved from 0.0916 to
0.0701, but the adjusted lower endpoint of the likelihood gain is
0.9981. The perfect-prediction ceiling versus USGS is 1.1991 on these
particular windows. Ablations, including the better-performing fixed
prior regime blend and gate, are exploratory, not candidates selected
after observing the sample. These are old, previously unscored target
windows on familiar sequences, not a new-period prospective result.

## Replay

With the pinned V5.23 data and external original USGS product cache:
```bash
python -m forecast_v556.study "$data" "$work" lock
python -m forecast_v556.study "$data" "$work" verify
python -m pytest -q forecast_v556
```

Compare the reproducible manifest against the frozen manifest; do not
overwrite it with new archive revisions. The raw catalogs remain
external. No parameters were fit on this panel.
