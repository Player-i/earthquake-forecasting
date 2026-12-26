# V5.71 · Failed acquisition checkpoint (no new score)

[Pre-query protocol](https://github.com/Player-i/earthquake-forecasting/commit/98d49739579d32cd451f1a1be8bf1e1503fe1798) · [Access ledger](access.csv)

All 14 query responses returned HTTP 200 but bodies beginning with
`Error 400: Bad Request`. ISC rejects the trailing UTC Z on both date
parameters; its documented syntax is UTC YYYY-MM-DDThh:mm:ss[.ssssss]
without a timezone suffix. None of the bodies contained a catalog.
The parser correctly refused them. **No target or skill result** is
available. The previous V5.64 recovery also found a changed canonical
ComCat digest for us7000te4b (expected
6dc5eed9f6e2593ef30b7fd1cd46d132de9189309c3dbdce4c08b5540267e817;
recovered c302c07f00c4d78ccacefb6b316c5734b8884586eaed388863419d8fb0b22443).
Do not change the prior digest or substitute the new label.

Direct regional feasibility screen: PNSN
and [NCSS](https://www.ncedc.org/ncss/) share data with ComCat; the
[ISC review status](https://www.isc.ac.uk/iscbulletin/) is only through
January 1, 2025. No complete independent M3/M4 truth was established.
[ISC event service](https://www.isc.ac.uk/fdsnws/event/1/) exposes
agency-attributed QuakeML; positive reports may challenge original
labels but silence cannot verify absence. In the next version replace
only the invalid timestamp serialization; do not change search geometry,
sample, model, magnitude cutoffs, or evidence gate.

29 V5.71 tests passed, including independent synthetic linkage,
boundary/depth and paired-score checks. Full available V5.23–71 suite:
351 passed, 2 skipped (external fixtures). No forecasts changed.
