# V5.64 · Locked second test of V5.63 on later original months

Use the V5.63 protocol, fixed model, controls, ablations, score and
decision gates without access to V5.63 scores. No tuning or pooling.
Nine previously studied sequences with new target windows, selected
by earliest disjoint original start from Sep 23 UTC onward, end no
later than Nov 22 UTC, 2026 mainshocks. Exclude earlier reservations,
protected aliases and the Southern California cap. Apply the original
clock and 300 s lead, product and exposure checks to all nine.
Use the original issue history even when later revisions exist.

For independent verification of these later months, request USGS
ComCat GeoJSON only after the release manifest and predictions are
committed. Require HTTP success, valid count below the API cap and
generation at least 28 days past the original end. The padded query
is filtered to the exact original circle and inclusive depth. Exclude
mainshock aliases and use half-open times and the V5.63 reporting bins.
Lock a canonical SHA-256 digest per response before scoring. Include
the issue ID and sorted target IDs, types, times, magnitudes and 3D
coordinates. Exclude volatile generation timestamps from the digest.
Abort on drift, missing data, duplicate IDs or scalar recount mismatch.
No other verification requests, post-score replacements or raw commits.

Additional diagnostic only. V5.58 retrieval buffers may have crossed
the edges of us7000tgb6 and us7000te4b, although no scored cells
intersect. Repeat on the other seven as a sensitivity check. The
nine-window comparison remains primary, whatever the direction.
