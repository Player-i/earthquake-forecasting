# V5.94 — Catalog metadata gate blocked on exact date-file path

The pinned commit, full tree and catalog subtree all returned HTTP 200;
DataCite confirms the version-1.0 peer-reviewed capsule DOI and URL, but
the versioned Code Ocean endpoint returned HTTP 403. The exact GitHub
metadata gate failed on a nonexistent path in the frozen source: the
date-file basename was incorrectly written as `dates.csv` rather than
`ETAS_DROneDayMd295_dates.csv`. No source code/catalog/rate payload was
retrieved in this invocation; no performance score. Independent source
inquiry identified correct path for the same pinned blob SHA/size. Freeze
a separate narrow path-only repair before rerequesting these objects.
Seven unit tests independently passed, but did not catch live path naming.
No source gates weakened.
