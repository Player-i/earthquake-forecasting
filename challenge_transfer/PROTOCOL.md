# Aotearoa New Zealand geographic transfer

This comparison was designed after the California results. The catalog,
counts, date range and magnitude types were inspected before model fitting.
This is a retrospective test. All results, including losses, will be reported.

Use the [GeoNet QuakeSearch CSV](https://quakesearch.geonet.org.nz/csv?bbox=164,-48,180,-34&minmag=4&startdate=2000-01-01&enddate=2026-01-01)
with SHA-256 `91dc86ca05931c6e9c6c7e54ec3ecbd65ca9e71744894965343d7472e229766e`.
Take only `eventtype=earthquake` in the rectangle 164–180° E and 48–34° S,
at any depth, with preferred raw magnitude at least 4.0. Use preferred
origin times in UTC at millisecond precision and round magnitude to tenths
after filtering. Keep original locations in histories and use clipped
0.001° cells for all scored locations. Calendar years 2000–2004 are prior
history (1,935 reports), 2005–2015 are for fitting (3,257) and 2016–2025
for evaluation (2,414). Revisions enter at origin. No live-use claim.

Transfer the V5.10 recipe with the SCEDC M3.0 settings and a local M4.0
cutoff. Refit both ETAS models and all learners on local pre-2016 data.
Use regional and adaptive-background ETAS, each with and without the same
completed-block count correction. Start each correction at unity. Keep every
30-day block, including quiet periods and the final partial block. Use the
usual train and assessment control seeds 103 and 104, and independent
completed-block calibration seeds 5100+i and 6100+i, respectively primary
and sensitivity. Preserve the regional exposure charge.

Report exp(total log-score difference / number of reports) against each
alternative and the strongest fixed alternative over the whole window.
Resample consecutive groups of one or six blocks in paired fashion, retaining
the partial tail. Use 2,000 draws, seed 1, re-selecting the best fixed
alternative on each draw. Intervals are descriptive. Neither this transfer
nor the choice of four controls establishes a worldwide ranking.

Use geographic latitude and longitude without planar reprojection. Use
the V5 sphere (6,378.1 km radius), its latitude-dependent cell area, regional
ETAS kernel integration and unchanged reporting-cell quadrature. Use exact
spherical rectangle area for the uniform regional background. Apply
`floor(10 m + 0.5) / 10` to decimal magnitudes. Round each query coordinate
to the nearest multiple of 0.001°, with half-cell ties toward positive
infinity. Evaluate the learned factor at that center and multiply the
regional cell mass by it. Both background and triggered sources retain their
original GeoNet coordinates. There are no simultaneous preferred origins.
