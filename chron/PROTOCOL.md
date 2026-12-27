# Chronological weekly M4+ experiment

## Data boundary

Compare weekly binary M4+ probability with issued USGS on active sequences,
one release per mainshock. Keep the previous eligibility rules. At least one
prior M3+ is known at the issue cutoff. A positive outcome is any recorded
earthquake of raw magnitude at least 3.95, excluding the mainshock and its
aliases, in the issued circle and depth limits during the half-open seven days.
Include all negative weeks. Never use target catalogs to build predictor
features. Use the same probability clipping [1e-6, 1-1e-6] in the log score
of both models. Gain is exp(mean paired natural log score difference). The
goal is a ratio of at least 1.30. Brier score and extreme probabilities
diagnose overconfidence.

Keep December 2025, the late-issue stress sample and the reserved studies out.
Any newly acquired labels are for separate evaluation of frozen recipes only.
Keep the two pending autumn issues separate from a genuinely new panel.
No tuning or stopping decisions on new data. Do not schedule collection.

## One historical validation pass

All 47 original active cases have been previously examined. No historical
calculation with these cases can establish a prospective win. The primary
chronological result uses the same 47 cases as the last forward diagnostic,
one prediction per cutoff. Only outcomes whose week ended at least 28 days
before the new issue's catalog cutoff can inform selection. Once scored, a
week's prediction is immutable, including when its outcome later enters
training. As a second check, freeze selection at the start of 2026, using
only earlier mature outcomes. Apply those same weights to all 22 later
active cases without updates. A previous fit using all 47 weeks cannot
serve as a chronological starting point.

The two full-data models remain intact. Rebuild their selection procedures
with dated labels as historical controls. The original proposals were
informed by prior research. Those diagnostic controls are distinct from
the actual frozen models and excluded from the new model's predictors.

## New search

Precommit one batch of 30 fresh agents, one candidate per round. This is
the historical project's original search length. All proposals must be
fixed before observing this experiment's chronological scores. No adding
rounds in response to those scores. A further search would require separate
validation. This keeps the target from becoming the selection rule on
the same examples. Agents receive no outcomes, USGS probabilities or
access to earlier scores. Drafts may run concurrently. Apply each round
sequentially to the incumbent in the specified order.

Use the original Southern California 30-round transfer as the initial
forecast. It predates the weekly USGS panel. Use the magnitude, completeness,
depth, radius, catalog summary, observed counts, issue age, and predictions
based on these inputs. Disallow IDs, absolute dates, coordinates, arbitrary
lookup tables, previous full-panel corrections, and USGS probabilities.
Each hypothesis produces a probability independently of the incumbent.
Pool probabilities using weights 0, 1/8, 1/4, 1/2, 3/4 or 1. Do not
accumulate unconstrained log-odds adjustments. Start each issue's search
from scratch on the eligible history. No fitted step until both classes
are represented.

Keep two pseudo-observations of weight on the starting model, one per
outcome class. At n mature cases its minimum weight is 2/(n+2). Apply
the prior once to the whole proposed mixture, not once per step. Accept
a positive weight only if the mean improvement over the current log
score after removing the single most favorable training case is at least
0.0005 nat and the Brier score does not increase. Choose the highest
such trimmed improvement, favoring smaller steps in ties. The guard
applies only to selecting weights. Score every evaluation case. Never
use USGS probabilities to fit or choose weights.

## Evidence

Report expected event weeks, Brier loss, negative and positive contributions,
extreme calls below 1% or above 99%, wrong outcomes with under 5% assigned
probability, worst log loss and paired bootstrap uncertainty. Use 20,000
resamples of overlapping time/space groups. Also report the empirical
perfect-information and probability-mixture upper bounds. Freeze the last
weights learned from eligible historical cases for use on distinct
future issues. A local hash documents integrity, not external registration.

## Amendment before any new proposals or scores

The requested target increased from 1.30 to 1.50. Retain all other rules.
A score of one is the maximum probability any model can assign the correct
outcome. If the geometric mean assigned by USGS exceeds two thirds, the
1.50 target is impossible on that sample. Report the resulting ceiling,
including under the original 1.30 target. Do not redefine the task, pick
favorable sequences or substitute a different skill metric. Record actual
progress and scientific limitations even if unbiased superiority cannot be
established. Use the same model for every independent proposal.
