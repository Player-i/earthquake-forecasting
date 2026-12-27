# V5.43 · Unscored 48-hour transfer

[Protocol](../../forecast_v543/PROTOCOL.md) · [Frozen products](manifest.csv)

Nine new mainshocks passed the screen. Two releases were late and one
missed the nominal 48-hour lag. The candidate falls back to V5.29 unless
the issued history favors a persistent component. The final target week
ends December 13, 2026 at 04:00 UTC. The complete panel reaches the
28-day verification margin on January 10, 2027 at 04:00 UTC. No
outcomes have been requested. No task is scheduled.

## Reproduce

Python 3.12, NumPy 2, pandas, pytest and curl. Keep all raw files outside
the repository. Rebuild the inputs now from pinned USGS product hashes.

~~~bash
work=$(mktemp -d)
python -m forecast_v543.replay "$work" inputs
python -m pytest -q forecast_v543
~~~

To audit the original selection, use the [V5.42](../v5.42/README.md)
retrieval directory and V5.23 archive variable data. Run the following
once in that directory's fresh copy. A changed discovery population or
late revisions should be investigated before substituting any products.

~~~bash
python -m forecast_v543.cohort "$data" "$work"
cmp "$work/short-screen.csv" results/v5.43/manifest.csv
~~~

Only after the entire panel matures, use the inputs directory to run
`python -m forecast_v543.replay "$work" collect`. Commit the resulting
response hashes in Git before the first score. Then run
`python -m forecast_v543.replay "$work" write` followed by
`python -m forecast_v543.replay "$work" verify`. Keep the original
response files external for exact reproduction. New API requests may
return different bytes, including different server timestamps.
