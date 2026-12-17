# V5.26 · Where did the USGS comparison change?

Decompose the frozen V5.23 probability scores, leaving the same products,
thresholds, circles, depths, panels, December embargo and scoring bounds.
Reproduce both seven-day panels and add the one-day forecast starting
at the same time. Change the integrated future duration to one day only.
Use the pinned November extract and exact archived windows and counts.
Split paired log differences into hits and quiet windows. Report paired
gain, Brier, expected and observed hits, all nonempty strata defined by
issued completeness above vs at/below target, mainshock below 6 vs ≥6,
prior same-threshold observations none vs any, nominal lag 48 hours vs
other and issued location inside 24–50 N, 125–66 W vs outside.
Use V5.23 overlapping seven-day groups for both horizons and 10,000
paired draws, seed 523. This is diagnostic on examined sequences.
Do not infer hidden physical events from missing catalog entries.
