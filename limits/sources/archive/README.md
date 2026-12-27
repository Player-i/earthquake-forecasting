# Western Canada, northern California and EMSC

Use the provider-specific monthly reports in [TheShelterApp/earthquakes-feed](https://github.com/TheShelterApp/earthquakes-feed/tree/beeeb1a341911021d4ff465f280321864702bbc9) before its provider fusion. The script verifies the index digest, source, complete monthly query windows, original compressed checksums and row counts. Copy acquire.py into a fresh archive directory and run it with Python 3.13 and PyArrow 22. It materializes the 2000–16 and 2017–22 splits separately. Keep both files outside the model tree. Source use and redistribution remain subject to provider terms.

* nrcan derives from Natural Resources Canada, Earthquakes Canada. Contains information licensed under the Open Government Licence – Canada.
* ncedc derives from the Northern California Earthquake Data Center.
* emsc derives from the European-Mediterranean Seismological Centre. Two geographic subsets share this source.

Keep provider identifiers, origin milliseconds UTC, reported magnitude, latitude and longitude in degrees and km depth. Exclude missing values, known non-earthquake types, depths outside −5 to 700 km and magnitudes outside [2.95,10). Collapse exact duplicate observation tuples. Apply the study rectangles, dates and disk containment in limits/data.py. Earlier source events serve as past context. Revised catalogs with differing detection and reporting practices can misrepresent the original information available in real time. No raw source reports are included in the release.
