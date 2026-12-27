# V5.99 — Calibration identity and reporting-definition diagnostic

The exact pre-assessment source passes all byte pins, but identity is not
unique: 2,977 nonblank rows, 2,972 distinct nonempty PublicIDs, zero
empty IDs. Three repeated ID groups involve eight rows: one identical
two-row duplicate, two groups with conflicting physical tuples. There
are 2,976 distinct complete rows and physical tuples. All physical
numeric fields and row widths parsed; no actual event identity or
physical tuple is reported or committed. This is a whole-file diagnostic,
not the calibration-period eligibility count.

The archive header also distinguishes ML, Mw and CD alongside focal
mechanism and moment-tensor parameters. The pinned source authors
explicitly use Mw (col 11) and CD (col 13) in their calibration catalog.
A generic preferred-origin GeoNet WFS/FDSN magnitude/depth is not proven
the same reporting definition or source coverage. This introduces a
separate source-consistency gate beyond repeated IDs: do not silently
treat conflicting moment-tensor solutions as separate physical earthquakes,
deduplicate without source justification, or compare incompatible
magnitude/depth definitions. Next seek documented moment tensor solution
selection and matching mature verification support, or a separately frozen
pre-assessment preferred-origin calibration catalog and identical
reporting convention; first establish that the selected cohort and
baseline support are defined consistently and causally. No assessment
data, rate values or performance score acquired here. Two synthetic
diagnostic tests passed. No new empirical likelihood estimate.
