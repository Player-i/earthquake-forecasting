# Expanding-window adaptive ETAS plus boosted trees, SCEDC M3.0

This post hoc stress test was motivated by the smaller margins in the
[frozen-fit test](../challenge_ml/PROTOCOL.md). Keep its 86 blocks, both
assessment samples (primary and eight-seed average), feature and tree
choices, training sample settings, reporting cells, primary and secondary
count-update seeds, and paired 2020–25 interval method. Keep V5.10 fixed,
using the fresh scores in results/challenge_ml. Give only the challenger
the advantage of a more recent training window.

Refit adaptive ETAS and all six boosters from scratch twice using the
[expanding-window convention](../challenge_rolling/PROTOCOL.md), with
training from 1985 and the historical auxiliary period. For 2020–25,
stop fitting at 2020-01-01 exclusive. For January–November 2026, stop at
2026-01-01 exclusive. Filtering uses revised reports at origin time.
Revisions can postdate a fit boundary. This tests historical catalog
transfer, without reconstructing real-time data availability.

Compare the raw challenger, its cumulative count correction carried
across refits, and a reset at the second refit. Charge all partial blocks
at their own model's rates, including 2025's last two days. For each
window report all gains, the better fixed alternative, and both integration
settings. Include November alone as a nested diagnostic. The later fit can
reuse events previously scored in 2020–25 but no event from its own period.
Do not select a model by the test results.
