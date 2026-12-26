# V5.72 · Correct ISC timestamp serialization only

V5.71 failed before retrieving any catalog (14 HTTP 200 responses
containing explicit error 400 text rejecting both timestamp suffixes).
Freeze this repair before reissuing the same 14 requests. All V5.71
protocol clauses, including pre-existing hash recovery exception and
no scoring if any ISC request fails, remain unchanged. The only code
difference from V5.71 is removing the UTC timezone suffix from the
ISO timestamp per ISC's documented UTC grammar, and the result version
path. Same origin instants, coordinates, magnitudes, source constraints,
data vintage restrictions, score, inference, and ablations. No model
changes; no new target panels inspected. Empty returns remain nonproof
of absence. This is the sole repair attempt for the same request set.
