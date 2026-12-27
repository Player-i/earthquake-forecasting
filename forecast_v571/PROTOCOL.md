# V5.71 · Agency-attributed cross-catalog challenge of prior monthly classes

The 1.30× target is not established: V5.69 found one hypothetical missing
report could erase each monthly result; V5.70 used shared USGS labels and
covered no active month. Do not retune on these examined panels.

Freeze all 14 original V5.63/V5.64 decisions and their pinned forecasts,
including the original reporting geometry, time and depth. Obtain ISC
FDSN event QuakeML (https://www.isc.ac.uk/fdsnws/event/1/) once per
decision with all origins and magnitudes, no depth or magnitude query
cutoff, original start/end, and the previously examined search radius
(1.02 times original radius + 2 km, divided by 111.12). No expansion to
new times or regions. ISC selection uses the preferred origin so this is
not exhaustive of alternate origins. Record HTTP status, payload digest
and UTC retrieval time; never commit XML or events. Any HTTP/parse failure
is missing, not zero. No substitute provider or new period after opening.
ISC reviewed through 2025-01-01 per its bulletin status; none of the
whole decision windows has certified M3/M4 completeness. Even separate
agency solutions can share waveforms, event IDs and catalog reports.

Within each returned event use the preferred origin plus preferred
magnitude tied to that origin for the preferred-origin audit, and for
the alternate-origin audit use every origin whose creationInfo agencyID
is explicit and every magnitude tied by originID with the identical
explicit agencyID. Require finite origin time/location/depth and
magnitude, original half-open interval, spherical distance using 111.12
km/degree, original inclusive depth, native magnitude cutoffs 2.95 and
3.95 as in USGS reporting bins. Count only unambiguous positive reports;
exclude explicit non-earthquake event types (unknown/unreported type
allowed but flagged). All magnitude scales are native: disagreements
are potential reporting/scale/location changes, not verified omissions.
Summarize preferred class and maximum across all same-agency linked
solutions, and separately non-NEIC/US/USGS/ISC agency-linked solutions
(case-insensitive; other agencies not necessarily independent of USGS).
Compare paired classes (0 means no observed compatible positive report,
not certified absence). Report agency/magnitude types only in aggregate.

Primary falsification: does any compatible positive alternate report
exceed the original observed maximum class? If yes, quantify sensitivity
under the original label with the maximum of original and alternate
report class, never lower an original class. Use original, hash-checked
probabilities and normalized 3-bin log scores (floor 1e-6), separate
V5.63 and V5.64 panels; V5.29 and V5.63 vs issued USGS, exact paired
whole-mainshock bootstrap 95%. V5.63 mixture versus V5.29 is the
persistence ablation. Score only if all 14 queries succeed and parse;
otherwise preserve access ledger and no new score. Zero discordance
does not validate absence or independent skill. Report match coverage,
unknown types, positive disagreement counts, and explicitly no benchmark
promotion or claim of an independent forecast improvement. No learning,
calibration, or forecasts are changed. Protocol and tests precede queries.

HTTP 204 with empty body is a successful zero-return query; XML must be
valid QuakeML eventParameters, not an HTML/error document. Treat a
response reaching the documented 40,000-event limit as incomplete.
Exclude possible mainshock identity if original mainshock falls in
query interval (all locked intervals start more than nine days after
the original mainshock; verify at runtime). Missing origin associations
or provenance are non-evaluable rather than evidence of absence.

Before freezing, recovery of the already-examined V5.64 ComCat cache
returned one changed canonical target digest (us7000te4b); no altered
label may be substituted. Authenticate each original target individually.
If the full ISC collection succeeds, report V5.63 as planned; for V5.64
report only the original hash-matched subset as a separately labeled
recovery diagnostic, never a full-panel estimate. A missing prior label
is reported as unavailable; retain the changed digest in a separate
recovery ledger and keep the published original digest immutable. This
pre-existing recovery problem is independent of the ISC responses.
