# V5.88 — Authenticate original CSEP member HDF5 structure without reading rates

Conditional successor to V5.85 only when the complete original
ETAS_DROneDayMd2.95_1day.hdf5 was verified against pinned archive CRC32,
both SHA256s and exact compressed/uncompressed size. No substitute member
or partial extraction. This is a source-only gate, not an assessment.
No rate arrays, target catalogs, calibration, or scores are accessed.

Use the V5.85 committed acquisition ledger, which must record ok=true,
stage=verified_member and the exact V5.79 member name, sizes and CRC.
Rehash the local external source bytes before HDF5 access and compare the
ledger. Require the path outside the checkout, no symlinks and no Git
ancestor. Use h5py read-only to inspect link types, group/dataset layout,
dataset keys, shape and numeric dtype, not dataset values or attributes.
Refuse external/soft links, named types, unexpected group depth, ambiguous
dates or duplicate dataset dates. The V5.78 pinned converter's date regex
matches month_day_year in the third-level dataset key, and its ten-column
format is the native CSEP gridded-forecast row format. Audit dates July 1
2016 through June 30 2018 inclusive; published CSEP metadata states 18
missing days (712 of 730 total). Require all named arrays have two
dimensions and ten columns, nonempty, numeric. Report shape/dtype counts,
coverage and the exact 2017-01-01 through 2017-03-31 available-day list,
chosen before any array access (same calendar reservation as V5.76 but
independent full source identity). Never use V5.76 dashboard missing mask
to fill, omit or replace original days. Do not read dataset attributes or
data, follow links outside the pinned member, or compute rate totals.

The archive paper DOI 10.1038/s41597-025-05766-3 identifies the 24-hour
prospective test archive; the source acquisition and metadata audit do
not themselves prove individual historical receipt clocks. The original
member is not assumed equivalent to the derivative dashboard's ETAS_DR
label. If layout, source, coverage or identity do not agree, fail closed.
A separate locked assessment protocol must require original native
reporting bins, active mask and rate units, explicit matched target
membership, and no unverified calibration labels. The Q1 2017 dates overlap
previous California development years, not a blind temporal holdout.
No prior protected targets accessed. Only aggregate metadata and hashes
committed; raw HDF5 remains external to Git.

```sh
PYTHONPATH=/path/to/h5py python -m forecast_v588.audit \
  /tmp/csep-v585-cache/ETAS_DROneDayMd2.95_1day.hdf5 \
  results/v5.85/acquisition.json /tmp/v588_replay.json
python -m unittest forecast_v588.test_audit
```
