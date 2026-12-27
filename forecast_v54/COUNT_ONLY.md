# Can late reports help with counts alone?

This exploratory comparison was motivated by the separate count and location
terms on the first set of 2023–25 dates and the 2026 check. On those dates
the M≥3 delay adjustment improved the count term but hurt the location term.
This follow-up leaves both original results unchanged.

Test a fixed intervention with the same calibration and scoring code. Take
the expected daily regional count from the delay-only forecast and multiply
it by the original unmodified conditional map. This retains the count score
from delay and the location score from base exactly. No fitted parameters,
combination weights or post hoc sign choice. Compare against both parents.
Do not use the earlier scores to change forecasts in any particular month.

Before scoring new dates, fix the schedule to the 13th and 27th of February
through December 2023–25, again with a strict 36-hour snapshot limit. Keep
the same annual labels and pre-2023 training. Compare seven-day M≥3 first,
then the three remaining threshold and horizon pairs as sensitivity checks.
Require full gains above one over both parents with and without the busiest
issue month. Report paired 95% intervals and event totals. Include quiet days.

These forecast windows do not overlap the original target dates. They are in
the same years and can share sequences and history, including events seen
as inputs to a different forecast. The design was motivated by later data.
This is a robustness test on other dates, not independent prospective evidence.
