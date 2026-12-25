# V5.24 · Independent autumn ComCat retrieval

Before viewing V5.23 scores, freeze a disjoint replication on later
issues with a different retrieval path. No use of third-party labels
or event lists. Keep all models, scores, thresholds, grouping and seeds
from [V5.23](../forecast_v523/PROTOCOL.md). Primary seven-day M3+
versus the actual USGS product. Require lower 95% paired bound >1 for
evidence here and at least 50 for the goal. This small transfer cannot
replace larger prospective verification.

Discover the 21 2026 ComCat OAF events by [the query](discover.py)
on December 17, 2026. Mainshock date screen September 23–November 12
is only for retrieval. Take the single first US UPDATE within 47 to
49 hours of the catalog origin, then verify the archived nominal
48-hour lag against its own mainshock. No replacements. Require
October 1 through November 11 inclusive UTC forecast start (no
prior-panel sequence reuse), both publication clocks strictly before
start, technical catalog, circle and original counts as before.
Lock hashes, record exclusions. Require 28 days after the target end.
Keep the prior evaluation separate. No live output.

Rebuild labels directly from the USGS public FDSN service using
a padded circle and inclusive query end, then exact USGS geometry
and half-open windows locally. Check event types, depth, raw magnitude,
mainshock identifiers and completeness. Pin raw response hashes and
report aggregate hits only. A later ComCat query may have revised labels.
Recompute primary gains from aggregate weekly hit indicators using
a separate implementation. No model selection from the results.
