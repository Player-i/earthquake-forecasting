# How big an advance the robust PMF is

Within its own question, whether large earthquakes share a detectable hours-long precursor, the result is a large step. On the same data the robust PMF needs 5.9x less precursor moment than the published method and 3.1x less than the critics' filter, about half a magnitude unit, and it turns a dispute about noise into a quantitative exclusion. Against geodesy as a whole it is a solid gain, not a breakthrough: its limits sit at or below the best near-field bounds published for Tohoku, but stay orders of magnitude above the nucleation slip that borehole strainmeters have bounded, so it tests the claim of a large universal precursor, not how earthquakes start.

## Same data, three methods

| Method, NGL 5-minute GPS | Precursor found in 50% of windows | In 90% | Moment needed vs the best row |
|---|---|---|---|
| Bletery & Nocquet stack, 90 earthquakes | Mw 6.57 | Mw 6.69 | 5.9x |
| Critics' far-field filter, 59 earthquakes | Mw 6.38 | Mw 6.51 | 3.1x |
| Robust PMF, the same 90 earthquakes | Mw 6.17 | Mw 6.29 | 1.5x |
| Robust PMF with Noto 2024 added | Mw 6.05 | Mw 6.14 | 1x |

All rows use the same null windows and the same planted precursor, at a 0.1% false-alarm rate. On the paper's own 90 earthquakes the robust PMF alone gains 3.9x over the published method and 2.1x over the critics' filter, which was published as a blog post and code rather than a paper [Bradley & Hubbard 2023](https://earthquakeinsights.substack.com/p/earthquake-precursors-not-so-fast); Noto adds the rest.

The claim under test needs a precursor of about Mw 6.3. The authors' own reply puts the stacked signal at a cumulative moment equivalent to Mw 6.3, and defends it on two grounds: far-field filtering may strip real tectonic signal, and random noise windows reproduce the signal only about 0.03% of the time [Bletery & Nocquet 2025](https://doi.org/10.26443/seismica.v3i2.1383). The new measurements answer both. The far-field filter keeps 98% of a precursor placed at the hypocenter, and a stack that is exactly blind to network-wide motion would catch a Mw 6.3 precursor in essentially every trial, about 2.3x more moment than it detects half the time, yet it finds nothing (p = 0.52). Noto alone would show that precursor at about 7.7 standard deviations and shows +0.2. The original analysis [Bletery & Nocquet 2023](https://doi.org/10.1126/science.adg2565) (not read in full) is the one reproduced here, to r = 1.82 and SNR = 3.86.

## Against single-earthquake instruments

The strongest published bounds come from Tohoku, and the new limits match or beat them. Ocean-bottom pressure gauges above the source ruled out preslip larger than about Mw 6.2 near the hypocenter, counting slip as detected when it would exceed the roughly 2 cm noise at one gauge [Hino et al. 2013](https://doi.org/10.1007/s11001-013-9208-2). Hi-net tiltmeters excluded more than Mw 6.2 on the deeper part of the rupture but only Mw 7.3 near the hypocenter [Hirose 2011](https://doi.org/10.5047/eps.2011.05.009). A stack of 238 tiltmeters, built the way Bletery and Nocquet stack GPS, bounded slip in the last 2 hours at 5.0 × 10^18 N m (Mw 6.4), one standard deviation of its noise, and would have revealed the Mw 6.9 Tohoku moment of the GPS claim [Hirose et al. 2024](https://doi.org/10.1029/2024GL109384). Noto alone reaches Mw 6.05 at three standard deviations, or Mw 5.7 on the same one-standard-deviation footing: about 10x less moment than the tilt bound.

That gap comes mostly from geometry, one GPS station 4.6 km from the epicenter, not from GPS outperforming tiltmeters. What the method adds is a way to use such stations without being fooled, and the danger is real: an analysis of the 2023 Kahramanmaras earthquake found a Mw 7.0-equivalent precursor in daily-processed GNSS that vanished when the same 48 hours were processed continuously, an artifact of the day boundary [Wang et al. 2026](https://doi.org/10.1016/j.eqrea.2025.100392).

## Limits of the advance

Slip at nucleation scale stays far out of reach. Near-field borehole strainmeters bounded the final nucleation slip of the 2004 Parkfield earthquake below 2 × 10^12 N m (M2.2), about three millionths of its moment [Johnston 2006](https://doi.org/10.1785/0120050822) (not read in full). The robust stack's limit is about 0.7% of the moment of a Mw 7.5 mainshock and some 760,000 times the Parkfield bound. The comparison also rests on unreviewed work: the settings were chosen on the same 90 earthquakes, by planted-signal sensitivity only; Noto's information rests on one station; and the test assumes the same precursor on every earthquake, a scaling that the authors themselves call unresolved [Bletery & Nocquet 2025](https://doi.org/10.26443/seismica.v3i2.1383).
