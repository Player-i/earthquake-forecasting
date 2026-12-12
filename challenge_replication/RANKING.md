# Combining the head-to-head runs

This is a retrospective synthesis after seeing the original and rolling
ETAS, Deep-STPP, mixture, GeoNet and adapted ST-NKF results. Additional
competitors are being fitted. Keep all successful specified configurations,
including a stronger in-house model if found. Compare exactly matched
Southern California M3.0 reporting cells and windows. Score 2020–25 and
January–November 2026 separately. Use all 86 blocks, including quiet and
partial periods. November is a subset for inspection, not another trial.

The primary scoreboard includes V5.10, six original ETAS variants, six
refitted ETAS variants, raw and updated Deep-STPP and adapted ST-NKF with
validation-only selection, raw and updated adaptive ETAS with boosting,
and raw and updated compact AutoSTPP if its fit and numerical checks pass.
These are configurations. Some coincide, share code or share fitted
weights. Report separate best ETAS, neural and all-rival comparisons.
Rerank using the secondary assessment integrations for both boosted
methods. Keep extra seeds, other calibration paths, whole-block mixtures
and any oracle or different forecast horizon as separate diagnostics.
An integration sensitivity must never replace a primary score.

For the longer window, apply 2,000 paired 180-day group resamples
(NumPy default_rng, seed 1) reselecting one strongest fixed rival in every
draw. Show deletion of each group, retaining both quiet periods and the
final partial group. These ranges exclude retraining, selection and
catalog revisions. Give report counts and both total and per-report
differences, retaining scores even when the candidate ranks below first.

The GeoNet M4.0 regional refit is a separate 2016–2025 contrast against
four ETAS variants. Do not average across regions, magnitudes, processing
rules, operational issue times or forecast horizons. These tests cannot
award a world rank.
