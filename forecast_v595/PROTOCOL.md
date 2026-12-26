# V5.95 — Path-only repair for V5.94 source metadata gate

V5.94 failed with KeyError for the exact named preprocessed forecast dates
file. The independent pinned tree metadata inquiry identifies the exact
path `preprocessed_inputs/ETAS_DROneDayMd295/ETAS_DROneDayMd295_dates.csv`
for unchanged Git object d67b970abfd516ffb3d6c227d05a0cb6fa4c3291
and size 10,576 bytes. This is the sole protocol change. Copy V5.94
implementation and tests, correct this path; no other metadata, source,
catalog, receipt, security or scoring gates changed. Preserve V5.94
failure. Dates file contents, forecast rates and earthquake catalogs
not requested. See V5.94 protocol for full source names and conditions.
Run `python -m forecast_v595.audit /tmp/v595-audit.json` and
`python -m unittest forecast_v595.test_audit`. No metrics or assessment.
