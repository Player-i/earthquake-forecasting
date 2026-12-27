# V5.27 · Does delayed small-event ETAS close the ensemble gap?

Use revised SCEDC 1981 onward, rectangle 32–37 N and 122–114 W.
Input events.csv SHA256 7a3a7a6c927c5ea5e19c7a0fbdefd4473a6a2970a31ae11bf4b0ea9ec65ced67.
Score raw M≥2.95 as reported M3 targets. Large parents have marks rounded
half up to tenths and enter strictly after origin. Raw 2≤M<2.95 enters
strictly after origin plus one day and one microsecond. Age from origin.
No later revision times are known. This matches simulated history access,
not an archived release deadline.

Take V5.2 regional SCEDC_30 uniform background and large-parent kernel,
plus just the SCEDC_20 triggering kernel for small parents, both from
results/v5.2/manifest.json (759aa353ff2019dfa41c89ae67ab24cceac79553b9cc0b0786002b789ed09e5b).
Fit nonnegative amplitudes of the three terms for M3 targets only,
maximizing integrated natural log likelihood on 2014–19. Independently
refit with no small parents as ablation. Retain unscaled regional M3 as
a numerical check. Charge the regional compensator in days and km²
and use probability mass over clipped 0.001° reporting cells, 2×2
Gauss–Legendre with 4×4 numerical check. Use the V5 NPP integration convention.

Compare unchanged archived quorum_lag scores (ten/audit/blocks.csv SHA256
d54436dbf0071dd7564a37960489410564edaaea226bf85bde28eff60f3f441c)
against both, plus full ETAS against ablation. Use every aligned block,
including remainders. Primary Jan–Nov 2026, secondary 2020–25.
Estimate exp(sum paired differences / total targets) and 95% paired
circular bootstrap intervals using 10,000 draws of two and six adjacent
blocks, seed 527, truncating to panel length. Omit empty draws. Require
both two-block panel lower bounds above one for consistent superiority.
Both panels were previously examined. This is a diagnostic replay,
separate from issued USGS probabilities.
