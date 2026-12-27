# V5.10 comparator audit 1 · equivalent count updates

Keep V5.10 unchanged at revision 62c911af3af654263ca7fbbf9cab1a47d38196d2.
The reported 52.88% median development advantage was against the project's
adaptive-background ETAS. Its background varies in space, but it did not
receive V5.10's online count correction. These three revised SCEDC panels
have been examined. Freeze the following additional comparisons before
computing new scores. Do not treat the results as prospective.

## Primary and secondary contrasts

1. Primary is V5.10 versus adaptive-background ETAS with the same count
   update. Use each model's own integrated expected count. Also reproduce
   the previous comparison against unadjusted adaptive ETAS.
2. Transfer EarthquakeNPP's published ETAS parameters with their original
   reference magnitudes, and separately use the recovered regional ETAS
   refits. Score each with and without the count update. Preserve fitted
   regional background mass under the spherical area measure. The supplied
   fit used the upstream catalog preprocessing. Label this as parameter
   transfer, not an exact rerun of any published score.
3. Use V5.10's 2020–2025 data, historical training boundary, reporting
   cells, strict event history, observation filter, polygon, regional
   compensator and 74 evaluation blocks for each threshold. ETAS event
   scores integrate each reported cell using the V5.2 converged quadrature.
   Check the recomputed unadjusted adaptive scores against the archive.
4. Each adjusted ETAS receives factor one initially. Later apply the ratio
   (200 + prior reports)/(200 + prior unadjusted exposure), capped to
   [0.6, 1.5], using completed 30-day blocks only. Use each ETAS model's
   regional integral directly. This avoids introducing additional sampling
   error. Include the last two days in the score. Repeat V5.10's original
   independent calibration stream sensitivity against the primary comparator.
5. Report all comparisons and paired 30- and 180-day block bootstrap
   intervals with the original 2,000 draws and seed. Use V5.10's conditional
   integration error in comparisons against ETAS. An exposure change s
   adds N log(s) − (s−1) E to that block's log likelihood. Check both terms.
6. For each threshold, compare with the best total score among the six
   ETAS arms, holding each arm fixed across the entire period. Report the
   median of the three task gains. Do not pool nested events. For an
   additional uncertainty check, resample aligned groups jointly across
   thresholds and reselect the strongest full-window arm on every draw.
   Compare with 1.5288 as a research target, without a superiority claim
   unless the lower bounds clear that value.

This tests one possible source of the lead. It cannot establish superiority
over models outside the comparison or generalization to unrevised catalogs.
