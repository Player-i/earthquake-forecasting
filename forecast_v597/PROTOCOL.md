# V5.97 — Geometry-only diagnosis after V5.96 native-mask rejection

V5.96's separately frozen source-only preparation stopped on the exact
PPE native active mask differing from generic pyCSEP NZ canonical nodes.
No calibration catalog interpretation or assessment target access followed.
Do not relax the gate, tune, or score that version. This successor diagnostic
will only inspect the exact already authenticated two native forecast table
geometries and canonical midpoint file, retaining dual immutable hash
verification from V5.96. No new transport or target requests. The ASCII DAT
source bytes necessarily contain rates, but this code does not parse or
interpret rate column 8; reads only lower/upper spatial, depth, magnitude,
and flag fields. No raw individual rows, rates, calibration or target
catalog access/output. No score.

Preserve the documented 0.1° reporting cells, midpoint-to-corner shift,
[0,40) km depth, 41 ordinary lower magnitude edges beginning M4.95, regular
ordinary upper edges, terminal M8.95+ with finite consistent numeric
sentinel >=9.05. Use frozen longitude normalization [0,360),
strict tolerance 2e-5, exact unique bin/cell keys, binary flags consistent
over all magnitudes and complete magnitude support. Verify original
source bytes via existing dual-hash pins.

Aggregate each native model's all-row geometry and active-flag geometry
separately, compare both to canonical, then compare exact PPE and SUP
all/active cell sets and full bin sets. Report only cardinalities,
intersection and difference counts, deterministic geometry fingerprints,
terminal edge range/consistency; no individual cells. The prior pyCSEP
general NZ mask need not necessarily be a given historical model's mask:
Graham's exact source script lines174–181 explicitly uses PPE native region
for both PPE and SUP in its evaluation. But this diagnostic does not
authorize removal of canonical gate or scoring. A later, independently
frozen source-supported reporting convention could use exact common native
active mask only if both models demonstrably agree on full reporting cells,
flags and magnitude support, with discrepancy to generic canonical exposed.
No post hoc intersection or repair of disagreeing native grids, no target
data until that independent protocol.

Reproduce after protocol commit with:
`python -m forecast_v597.diagnose /tmp/v596-source-cache /tmp/v597-geometry.json`.
Tests: `python -m unittest forecast_v597.test_diagnose`.
