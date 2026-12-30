# V5.118 — official USGS OAF native-endpoint audit

This version is metadata-only. It does not retrieve forecast payloads, catalogs, labels, weights, or assess a new panel. It freezes a strict gate for a future comparison after V5.111's historical-release and reservation blockers are resolved.

Accept only production `source=us`, `type=oaf`, original `status=UPDATE` records with unique `(source,type,code,updateTime)`, separate SHA-256 locks for `forecast.json` and `forecast_data.json`, a separately authenticated source receipt, and externally attested aliases, exact native cells, region/depth/magnitude semantics, catalog cutoff, and public receipt. The original window must lie entirely in a predeclared genuinely new assessment period; it must have at least 300 seconds of public lead, `indexTime >= updateTime`, and no unresolved superseded/delete ambiguity. Prior alias and physical space-time reservations must be complete before opening any payload.

The sanitized manifest contains hashes and clocks only. It must contain no forecast probabilities, rates, coordinates, magnitudes, labels, event IDs, payloads, or raw catalog data. A passing manifest is only a necessary provenance screen; the code returns no score and never proves authenticity from a hash or boolean alone.

When a later source steward supplies authenticated forecast objects, use V5.116's endpoint separation: published binary exceedance probabilities or disjoint M3/M4 category scores where native semantics match; exact count classes only with an authenticated complete mass vector and explicit overflow; quantile/interval loss for exact published quantiles; mean-based Poisson score only as a labeled quasi-score. Do not infer a full predictive PMF from mean, quantiles, bars, or exceedance probabilities.
