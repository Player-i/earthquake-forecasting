# V5.69 · How many missing reports could erase the apparent advantage?

Freeze this post-hoc test before computing sensitivity. The original
V5.63 and V5.64 outcomes and scores were examined earlier. This is
an identification check on those two studies, never fresh validation.
No model selection, fitting, pooling, new catalogs or revised forecasts.

Independently reconstruct the locked V5.29 declining rate and V5.63
mixture against issued USGS from the original issue pairs. Use
forecast_v564.audit for release and target checks with the original
30-day windows, geometry, reporting cells and prediction hashes.
Check original class counts and both joint gains before analysis.
Preserve the 1e-6 class floor and renormalization. Each month has a
different mainshock within its own study.

For each model subtract the USGS log probability from its log
probability in each class. Hold forecasts fixed. On a budget of at
most k affected windows, allow a hypothetical missing earthquake
to raise the maximum class within each such window. In the primary
scenario allow a move to M3–below M4 only if 2.95 is strictly below
the issue Mcat and to M4+ only if 3.95 is strictly below it. Mcat is
a scenario parameter, not an observed reporting boundary. In the
unrestricted ablation allow all upward moves. Never lower a class.
One changed window costs one unit regardless of class jump. The
worst-case construction can differ by model and supplies no estimate
of whether any report is actually missing.

For each k from zero to panel size, take each row's largest permitted
nonnegative reduction in paired log score. Subtract the largest k
reductions from the original sum and exponentiate the average.
This is exact by additivity. Report the first k at which that ratio
is at most 1.30 and at most 1.00, with -1 for unreachable. If k=1
suffices, a single affected window could erase that margin under the
stated assumptions. The unchanged k=0 calculation is the control.

Use the exact paired bootstrap over n draws of whole mainshocks,
retaining paired forecasts, outcomes and Mcat. Re-optimize the
budget on each resampled panel, treating repeated occurrences as
separate draws. Use inverse-CDF 2.5% and 97.5% percentiles with
multinomial multiplicities. These descriptive intervals quantify
panel resampling only. They do not quantify the probability of
missing labels, account for model selection or establish hazard skill.
