# V5.53: historical probability calibration

Fit the strict chronological calibration proposed after V5.47, V5.49
and the null daily trend result in V5.51. The fixed V5.47 model
provides nested weekly probabilities p3,p4 with causal history through
cutoff. Floor its three normalized categories as in V5.30. Use two
continuation-logit offsets (probability of M3+, and conditional M4+
given M3+) with independent N(0,0.75^2) regularization. Optimize the
weighted categorical likelihood. Each connected sequence/circle group
has total weight one. No tuning of the penalty or model family.
The same method separately recalibrates issued USGS as a strong
calibrated baseline. Ablate each offset separately. Retain the
unchanged V5.47, duration-matched V5.29, earlier persistent controls
and half blend. Do not save fitted parameters or weights.

Calibration is exclusively earlier scored weekly windows from
immutable V5.44 and V5.49 manifests, status OK, public index lead
>=300s, end <= December 1 2025, mature 28 days before Jan 1 2026.
Conservatively omit windows with any in-window record in the archived
query revised after Jan 1 2026 or unknown revision time. An archive
snapshot may still omit events deleted later; this limits historical
truth claims. Keep labels separate from 2026 targets.

## Assessment

Lock the 101 metadata-only day63 reservations in screen.csv with hash
d3839c7efcc9f4c02369b4fa010835f58c30ba25bd41cc8873239def654edc15.
Use only the 35 in 2026 for assessment. The 66 older weeks remain unscored.
No overlaps with earlier reserved cells or mainshock aliases in
calibration; conservative 600km Southern California exclusion for
2026 and December 2025/late autumn reservations as in V5.51. Do not
retrieve sealed labels. Require 300 seconds public index lead for the
primary group, with all pre-start releases as sensitivity. Validate both
original issue files, published probability bins, clock, exact region
and depth, technical catalog observations, and recount using the pinned
verification archive; neither candidate nor controls see target labels
before prediction. Freeze verified manifest prior to scoring.

Endpoint is per-week maximum magnitude class (below M3, M3 to below M4,
M4+). Follow V5.51 scoring, paired group bootstrap, Brier and active
checks. Primary references are issued USGS, V5.29, V5.47 and calibrated
USGS. Require all adjusted lower bounds above one, active gains
nonnegative and binary M4 ratios >=1 with >=1 observed M4 hit. Report
point ratio >=1.3 vs USGS separately; strengthened goal requires all
checks including adjusted lower bound >=1.3 vs USGS. Limit the claim to
this matched weekly task. No model promotion or live deployment.
