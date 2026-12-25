# V5.78 — Prospective CSEP derivative daily-unit provenance checkpoint

Do not score the V5.76 viewer totals as original daily-rate integrals
until the transformation from archived HDF5 rates to the derived
headers is authenticated. A unit mismatch can invalidate a matched
comparison even if both candidate and baseline use the same incorrect
scalar. This is a metadata/source-code audit and synthetic unit check
only; no catalog, target, HDF5, dashboard forecast values, or published
scores may be requested.

Use the public source configuration in
`pabloitu/csep-experiments@6577c3c99505da0151da766608d37c01baeece57/california-td`,
the earlier initial California configuration commit
`7b6088cdc8178ef141183087c64e7ce3e8b288f9`, and the derived dashboard
artifact commit `3a95491cceede8cf214fca5bb2dc48c780daece9`. Compare the
Git tree metadata for models.yml (not target files or contents).
Published models.yml specifies ETAS_DR time-dependent gridded and
forecast_unit: 1. Inspect the converter, the floatCSEP forecast loading
and dashboard export functions at tagged commits v0.6.1
`943a28422b774cfd035920a26e7a238fd4bc4a7e` and v0.6.2
`1f5e52b7a5b589710431336152fba8613cea1c61`, and pyCSEP pinned
`bd727aa37c3260431445bf7d98fbc2a96a8b1cd1`. The Scientific Data
archive documentation DOI 10.1038/s41597-025-05766-3 describes the
24-hour forecast's expected earthquake count in each grid bin.

Trace actual Python configuration propagation through both loader
versions. Test the conditional effect of forecast_unit=1 for all
daily windows in non-leap 2017, compare the unit=None identity path,
and show how rounding uncertainty widens if the scaling is inverted.
The audit may establish the transformation that would occur if the
public config was used; it must not infer the actual deployment's
settings from an artifact whose runtime config and source HDF5 are
unavailable. Report whether exact original forecast units are proved
or blocked, source links, synthetic checks, and required evidence
for a new pre-registered source-authenticated replica. No assessment
or paired performance estimate is authorized.

## Locked access allowlist and analysis

The only permitted raw source/config objects are the 16 URLs and
SHA-256 pins in `forecast_v578/audit_source.py:SOURCES`. These are:

- `california-td/config.yml`, `california-td/models.yml` and
  `california-td/convert.py` at the stated source configuration commit,
  and `california-td/models.yml` at the earlier commit.
- `floatcsep/model.py`, `floatcsep/experiment.py`,
  `floatcsep/infrastructure/repositories.py`, `floatcsep/utils/helpers.py`,
  and `floatcsep/postprocess/web_export.py` at each of the two stated
  floatCSEP commits.
- `csep/core/forecasts.py` and `csep/utils/time_utils.py` at the stated
  pyCSEP commit.

Git API requests are restricted to `/repos/pabloitu/csep-experiments/git/commits/{pinned SHA}`,
`/git/trees/{returned root tree SHA}` and
`/git/trees/{immediate california-td directory tree SHA}` for each of
the three stated commits. Do not access recursive trees, commit diffs,
forecast blobs, catalogs, dashboard headers, or other paths. Compare
the early and source models.yml Git blob to the byte-verified downloaded
source (expected Git blob e9a1dcd995983bdf89364e65e1bf325c23bf40df);
report the derived tree's config/model blob presence or absence without
reading its forecast contents. Record each access URL, digest, size,
status/error; source bytes and raw metadata remain outside Git.
A byte mismatch, missing resource, or ambiguous tree is a blocker.

Run `python -m forecast_v578.audit_source /tmp/v578_source_cache results/v5.78/source_audit.json --collect`
only after the protocol commit, then rerun without `--collect` against
the cache to reproduce without network. The output is metadata and
synthetic values only; preserve failures, never substitute another release
or dataset. Verify exact source statements inside the pinned classes
and functions for configuration propagation, gridded forecast loading,
calendar and unit scaling, pyCSEP data and its scale setter, converter
direct copying with decimal rounding, and the exporter totals before
rate quantization (both 0.6.1 and 0.6.2). The code extracts only the
two scale arithmetic expressions after exact AST equality against
locally approved statements; it evaluates them solely with synthetic
times and a local midnight-decimal-year equivalent. No downloaded
library, converter, top-level source, parser, or exporter is executed.
Unit 1 is expected to produce 1/365 up to 5e-13 absolute error in all
90 daily windows; None must produce identity. The toy sign-change and
inverse-rounding examples must not use any real rates or event counts.
The source check is conditional evidence of possible /365 scaling,
not a claim about what the archive headers actually represent.
The exporter substitutes zero for non-finite inputs and runs forecast
conformance before exporting, which is further reason not to infer the
archived rates by a scalar inversion alone. In particular the source
config names v0.6.1, while the derived artifact may reflect a different
generation environment. Even complete source-chain checks and matching
early/source model blobs cannot authenticate actual runtime settings.
Report source-chain pass/blocker status separately from the permanently
blocked artifact transformation, with assessment_score=null.
