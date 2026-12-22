# V5.73 · Complete the one interrupted request without replacing evidence

V5.72 had one HTTP 429, not a catalog observation. Retain the 13
successful V5.72 responses exactly, verify their URLs, status, UTC and
bytes against its committed access hashes; if any are unavailable
stop without re-fetching. After at least 90 seconds since the last
successful retrieval, retry only the previously rate-limited V5.64
us7000thsx request once. No changes in query, code for parsing, cohort,
geometry, model, score, labels, original digest policy or criteria.
The single remaining transport retry does not alter V5.72 syntax.
All V5.71–72 negative-result reporting rules are inherited. If the
request fails again preserve the 13 responses' provenance and no score.
If successful report the original and positive union stress scores
separately (not independent forecasts); V5.64 is restricted to its
hash-matched recovery subset if the prior original label is unavailable.
The earlier panels are already examined, and this is not a new
forecast assessment, a model tuning decision or a completeness claim.
