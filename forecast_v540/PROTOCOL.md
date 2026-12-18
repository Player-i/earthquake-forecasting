# V5.40 · Can recent excess activity flag another active week?

V5.39 gained on active weeks against V5.29 yet lost 7.72 nats there
against USGS. Test a transient response to unusually recent activity.
Only aggregate earlier results informed the design. No fitted coefficients
and no issued USGS probabilities enter the candidate.

## Selection and evaluation

Use the day-42 reservation and all selection, data, score, uncertainty
and advancement rules in the [shared protocol](../forecast_v539/PROTOCOL.md).
The ordered pre-index CSV has 123 rows and SHA-256
1168a0f2b89a4db152a380c2a5e2d0c6f63eb8df9a88909155abbb4a3617d64d.
Commit the verified manifest before scoring. Keep V5.29 as incumbent.
Include V5.39 as the pulse-off control (floor), V5.38, V5.36 and the
half-USGS blend. The active-week gain against the floor is a diagnostic.

## Frozen correction

With d observed days, n M3+ reports and k in (d−7,d], define

    f = log((d+0.05)/(d−7+0.05)) / log((d+0.05)/0.05)
    E = max(0, k−nf)

Conditional on n, nf is the expected recent count under the baseline
Omori kernel. Set E to zero for d at most seven. Treat half the excess
weekly rate as a transient component with a one-week half-life. Both
choices are fixed heuristics. At time t after cutoff in days the
additional rate is (E/14) 2^(-t/7). Its integral over the seven days
starting at age s is J = E 2^(-(s−d)/7) / (4 log 2).

Multiply V5.39 no-hit probabilities by exp(−qJ). Use q=1 for M3+
and the same V5.29 M4+ fraction as V5.39. No reports in the gap or
target week enter this calculation. This may increase quiet-week error
and double-count part of a burst already reflected in the total count.
