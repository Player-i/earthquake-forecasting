# V5.113 geometry track: area-preserving elliptical ETAS-like triggering

**Status: implemented and synthetically verified; no earthquake assessment opened, no candidate score and no promotion.** This is a candidate distinct from earlier repository interventions, not a claim of worldwide novelty.

## Prior-work overlap

- [V5.7](../forecast_v57/PROTOCOL.md) evaluated second/fourth angular harmonics of causal source bearings. Its ring averages did not by themselves preserve the regional integral.
- [V5.28](../forecast_v528/PROTOCOL.md) used a second-harmonic perturbation inside an entirely region-contained disk; it conserves angular integrals per radial ring.
- The new mechanism changes elliptical spatial scale rather than superposing angular harmonics. Its principal-axis direction is learned from the weighted local positional second moment available before each parent; the scale determinant is one. It preserves each parent's **total recorded-mask mass** relative to the isotropic arm (not necessarily each radial ring), including incomplete regions or boundary cells. The rotated 90-degree control applies the same anisotropy magnitude to the orthogonal axis.

The anisotropic 2D Student-t density in a declared native Cartesian kilometre coordinate frame is

```
k(r; d,q,M) = (q-1)/(pi*d) * (1 + r^T M^(-1) r/d)^(-q)
q > 1, d > 0, M symmetric positive definite, det M = 1
```

In the eigenbasis of the weighted scatter matrix, M has eigenvalues (a,1/a), where

```
w = exp(-r^2/(2*10^2) - age/90)
n_eff = sum(w)^2 / sum(w^2)
coherence = (lambda_max-lambda_min)/(lambda_max+lambda_min)
a = exp(log(2.5) * coherence * n_eff/(n_eff+8))
```

The source offsets must have strictly earlier physical origins AND report availability than the parent, age at most 365 days and nonzero distance no more than 20 km. Empty history gives M=I; the parent geometry is never revised as observations arrive. This guarantee depends on the caller supplying immutable historical report contents, not later revised coordinates with a historical timestamp. No magnitude, target flag or forecast score enters geometry. Aspect ratio is at most 2.5. The parent productivity and isotropic spatial scale d are external, preassessment-locked inputs.

`Source(x, y, origin, available, productivity, scale2, event_id)` requires a canonical event identifier. Both `issue_counts` and `causal_shape` reject repeated eligible canonical IDs (including identical rows and conflicting revisions), preventing duplicate triggered mass and inflated directional effective sample sizes. Identifiers of unavailable rows are not inspected, but availability timestamps must be finite. This guard cannot discover aliases for the same physical event or reconstruct old coordinate versions; those remain archive-ingestion responsibilities. IDs are transient and never returned or committed from a real catalog.

Rectangle mass is evaluated by deterministic conditional-t quadrature, not cell-center density times area. The bivariate t degrees of freedom are 2(q-1) and scale matrix d*M/[2(q-1)]. Reduction to a one-dimensional conditional integration follows the known conditional-t distribution (Ding 2016, [doi:10.1080/00031305.2016.1164756](https://doi.org/10.1080/00031305.2016.1164756)). Numerical unresolved masses and overlapping rectangle interiors fail closed.

For every parent, sum the raw masses across the selected mask and multiply each aligned/rotated cell mass by (isotropic total)/(same-arm total). Thus the exact integrated trigger expectation across the observed region is matched to the isotropic arm and redistribution alone distinguishes geometry. The matched regional expected direct-trigger count is productivity times the normalized modified-Omori integral over the exact forecast exposure, with original parent origin used despite delayed reports. Positive preassessment background intensities are identical. Only parents with availability strictly earlier than the fixed issue enter; new parents within the forecast window do not update the issued count.

## Tests on invented values

`python -m unittest forecast_v5113.test_geometry -q`: 12/12 passed, including independent 2D density quadrature, closed radial normalization, rectangle subdivision, rotational controls, boundary-masked mass matching, independent Omori integration, strict delay/tie filtering, fixed-issue future-invariance and invalid-input rejection. Independent review identified the duplicate-source failure before real-data use; two regression tests now cover duplicate identities, conflicting versions, missing eligible IDs, unavailable ID invariance and nonfinite availability. A separate 40-rectangle fixed-seed stress test gave maximal absolute subdivision residual 2.89e-16.

## Remaining empirical gates

This is an exact rectangular-Cartesian reporting-cell prototype, not a spherical latitude/longitude integration or a global model. A real adapter must lock the source and catalog, issue-time availability and deduplication, metric coordinate mapping, native reporting-cell definitions and projection-area convention, target magnitude population, temporal parameters, productivity and background from the **preassessment** calibration set. If the matched baseline uses a different geometry family or spatial scale, develop the equivalent isotropic member before claiming a comparison. Native cell integration requires computational optimization for large parent × cell products; no synthetic test claims scalability of full-grid forecasting. The model has direct triggers, not forecast-window future descendants. A fair operational test must choose exactly matched issuance information, frozen baselines, separate calibration/assessment and correct integrated likelihood conventions. Predeclare paired time/region uncertainty and report all ablations. When combining with an issue-time visibility model, use the same visibility across geometry arms and report both geometry-only and visibility-only controls. Spatially varying visibility can alter observed regional counts even if latent totals match. No real data or results were fetched in this track.
