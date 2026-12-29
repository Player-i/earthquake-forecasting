# V5.114 — joint geometry + completeness synthetic factorial experiment

Parent V5.113 result commit 2fbb392a8063fb5e78050043c2184441238a6002. Protocol frozen at cef98b71d1d5d63acab5dcba0ce9e0cb38da1836 and exact scorer committed at 22a41be38a6bd8b5c6357c75e54d5df0d0bdb5d7 before scoring. No actual operational score or earthquake data accessed. All four scenarios deliberately generated from invented finite-mask single-parent Gamma–Poisson populations, with 64 independent no-fit sanity sequences followed by 256 assessment sequences each.

Joint distribution shares one regional latent productivity: integrated negative-binomial total plus conditional multinomial spatial allocation. Both count arms use identical visible histories and future target exposure; both spatial arms use the identical reporting mask. All five arms evaluated, zero-report sequences retained. Paired 2,000 independent-sequence bootstrap. Likelihood includes quiet cells and factorial terms. Primary gain = exp(sum paired integrated nats / number of assessed reports).

| Scenario | Reports (zero-report sequences) | Geometry only / baseline | Completeness only / baseline | Joint / baseline, 95% interval |
|---|---:|---:|---:|---:|
| Aligned, correct law | 1,149 (3) | 1.04861 | 1.09513 | 1.14836 [1.11387, 1.18082] |
| Isotropic, correct law | 1,213 (7) | 0.94760 | 1.09741 | 1.03991 [1.01060, 1.06688] |
| Rotated, correct law | 1,254 (3) | 0.85852 | 1.11495 | 0.95721 [0.93045, 0.98104] |
| Aligned, misspecified history detection | 1,120 (5) | 1.04809 | 0.83886 | 0.87920 [0.83840, 0.91431] |

The exact joint model improves over incomplete-history-ignorant isotropic baseline under aligned correctly specified truth, but **fails** under wrong directional geometry or detection recovery. In the isotropic correct-law case, the joint underperforms the completeness-only arm (0.94760×). Under rotated truth, joint loses to the rotation control (0.81642×). Under wrong historical detection law, joint loses to geometry-only (0.83886×). Even the primary optimistic in-model control does not reach 1.30×. Do not tune these scenarios, simply multiply disparate intensities, treat synthetic simulator gains as empirical gains, or promote the joint correction. These conditional factorized assumptions are not proven true in real data. All details, six matched contrasts and uncertainty in synthetic_joint.json.

Independent direct integrated formula agrees with NB + multinomial score within 1.43e-14 nats over all scored sequences. SHA256 aggregate: fa66493a970d02e957901fecca33db73599acb275a2161893e5ea875f7cbdeda. 9 new tests; 145 tests V5.104–V5.114 pass locally. Reproduce:

```
python -m unittest forecast_v5114.test_joint -q
python -m forecast_v5114.synthetic_joint /tmp/v5114-synthetic.json
```

Prior V5.102 actual matched SUP result remains 1.01145173× with paired 95% interval [0.7262, 1.2828], five reports, inconclusive. Do not claim a new real-world gain. Evidence supports independently calibrating detection/report-delay recovery and directional uncertainty on earlier separate samples or retaining the matched baseline. The highest-value empirical next step is authenticated original historical issue-time data and preregistered independent assessment (USGS exact release and reservations, public international audit), rather than repeatedly optimizing synthetic panels. No raw catalogs, weights, local caches or event-level observations committed; no deployment, merge or main change.

Concurrent metadata-only follow-up: [NZ National Library web archive](https://natlib.govt.nz/a-z/new-zealand-web-archive) documents a broader catalogue with a limited full-text pilot. Exact GeoNet capture lookups via the filtered catalogue and Internet Archive timestamp/digest-only query were inaccessible in this environment; public indexed search did not establish an exact capture. Earlier operational manifests contain USGS product identifiers, timestamps and hashes but not explicit public URLs. No original-release receipt authenticated, and absence is not proved. No source payload or outcome fetched.

Fresh independent review: separate runner output was byte-identical to the frozen aggregate. A second implementation importing no repository model or runner independently integrated elliptical densities by double quadrature and exact piecewise history/target exposure (H0=4.1108738642, H1=1.5693620910, F=1.1924310439), recreated all four separate calibration and assessment streams, direct joint likelihood, arm means and paired intervals. Max absolute aggregate discrepancy 1.82e-12. No material mathematical defect identified; negative controls retained and no promotion.
