# V5.87 — Original GEFE Quadtree archive unavailable before source validation

Frozen protocol commit `7db9ae07180281499de4a61af33997c57f14a5d6`.

Identified the independent Global Earthquake Forecast Testing
Experiment's published [2022.02 release](https://doi.org/10.5281/zenodo.6305669).
The record is dated 2022-02-28 and lists a 52.4 MB archive (MD5
`1b1f59e08b0e347a23190b0fa45fc693`). This is a promising dated source of
global GEAR1 quadtree forecasts, which can support a genuinely new
geographical assessment. Before protocol lock, metadata checks found
the Zenodo API and file HEAD requests returned HTTP 403, GitLab API
returned 404 and the archive URL redirected to sign-in.

Postlock both predeclared direct file GETs returned HTTP **403** and
772 bytes; curl exited 0 because status was inspected explicitly. Both
response files were removed. The source MD5 could not be verified, no
ZIP/member bytes were opened, no forecasts or observations were parsed,
and no baseline/candidate assessment score exists. No data from earlier
or protected panels opened. This is an access gate failure, not a
forecasting result.

Reproduction (fresh absolute external paths, no Git ancestry):

```
python -m unittest -v forecast_v587.test_acquire
python -m forecast_v587.acquire --cache /tmp/gefe587_new --out /tmp/gefe587_new.json
```

Three synthetic tests passed, including strict hash/size and unsafe
member path rejection, and central-directory-only inventory with all ZIP
member reads prohibited. Keep the original ledger and use a new
output each run. A successor may separately verify a different
publicly dated downsampled GEAR1 artifact, but it must not be presented
as the original GEFE N25L11 submission.
