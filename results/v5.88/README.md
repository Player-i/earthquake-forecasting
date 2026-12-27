# V5.88 — Original CSEP source metadata gate passed

Frozen before member inspection: [cfca012](https://github.com/Player-i/earthquake-forecasting/commit/cfca0127a6c200ad9efdea0bafe0720471335e4c). Complete V5.85 source acquisition: [b6678a8](https://github.com/Player-i/earthquake-forecasting/commit/b6678a833175d2dc5716ee92bbbc8be90f8e943c).

Independently rehashed the 975,242,565-byte external HDF5 member against
the acquisition ledger. The read-only metadata contract passed:
712 native datasets, each shape (391782, 10) and float32, cover
July 1 2016 through June 30 2018 with 18 absent days out of 730.
The preselected January–March 2017 calendar has 85 available days,
with January 1, 2, 3, 8 and 21 absent. This matches the *calendar
availability* in V5.76 but does not authenticate dashboard model
identity or runtime scaling. No HDF5 data array or attribute was read,
no rates, catalogs or results accessed, no model score computed.
Individual issue receipts remain unverified.

Reproduce from the same independently authenticated external cache
using h5py 3.16.0 and Python 3.12. The replay command in the frozen
protocol requires a new external JSON output path. Four synthetic
structure/failure tests passed; full local regression through V5.88:
438 passed, five skipped (external fixtures), 15 subtests.
Two h5py synthetic fixture deprecation warnings are harmless.

Next: a separately frozen original-source assessment may read native
array values, validate all exact reporting cells, forecast units and
support before target acquisition; preserve unchanged fixed 0.95
challenger versus the original prospective archived ETAS forecast.
Historical issue-vintage calibration is not established, so do not
fit an adaptive count correction using revised assessment labels.
No protected windows or prior result ledgers altered.
