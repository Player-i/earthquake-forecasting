# Global CMT historical focal mechanisms

These files are public third-party copies of Global Centroid Moment Tensor Project data. The official download page at https://www.globalcmt.org/CMTfiles.html returned HTTP 403 from this workspace. Exact GitHub URLs pinned to repository commits appear in `sources.tsv`. The checksums in `SHA256SUMS` cover the five upstream files and the two extracts. No benchmark data enter the preparation or cross-check.

## Choosing an extract

* `gcmt_legacy.csv` contains 33,872 unique event names from 1976 through 2010. It is parsed directly from `lizstarin_all_events.ndk`, a five-line, 80-column NDK archive committed on 2014-10-09. There are 18,734 records before 2002 and 17,773 before 2001. Use this archive when an older catalog vintage or direct NDK parsing is preferred.
* `gcmt.csv` contains 67,221 unique event names from 1976 through 2024. It uses the paired GCMT CSV and exponent files in the NimaDolatabadi QGIS plugin repository, committed on 2026-12-08 according to GitHub metadata. The script drops records outside the selected years. There are 18,730 records before 2002 and 17,769 before 2001.
* `cossatot_gcmt_4_jan_2015.csv` is a separate GCMT conversion from January 2015, used only for quality checks. Its 18,734 pre-2002 event names match the legacy extract. Every matching record agrees in origin time, reference hypocenter, both nodal planes and Mw to the 2015 file's two-decimal precision. For the newer extract, the same checks pass for 18,725 shared pre-2002 names. Nine names occur only in the old version and five only in the newer one. Use a single vintage to avoid double counting. These checks establish consistency across conversions of the same scientific catalog.

## Time and availability

Origin times are UTC, distinct from solution times. This catalog is retrospective. No historical snapshot of the information available on the origin day is implied. Events through 2004 use O-00000000000000 with no solution timestamp. Standard S records in the newer extract have a median delay of 86.9 days, 99th percentile around 140 days, and a maximum of 196.2 days. One S record has a timestamp before origin and should be treated as missing for availability checks. The 17 quick Q records in this extract are a sparse residue. A solution timestamp describes processing and does not prove a public release time.

For forecasting, use only prior events with a documented prior availability cutoff. A 365-day origin-time lag is a conservative sensitivity assumption for historical mechanisms, without guaranteeing historical availability. Do not use the target event's retrospective mechanism as an at-origin input. GCMT has changing completeness and sparse early coverage, especially in 1976.

## Fields and conversion

Both extracts have identical columns. `event_id` is the GCMT name. `time,lat,lon,depth_km` give the reference hypocenter and origin time. Latitudes and longitudes are degrees north and east, longitudes in [-180,180]. Depth is positive downward. Origin seconds rounded to 60.0 carry into the next minute. `mw` uses (2/3) × (log10(scalar moment in dyne cm) − 16.1). The NDK exponent is in line 4, the mantissa in line 5. The CSV mirror stores the exponent separately, and event names must match exactly between files. `strike1,dip1,rake1,strike2,dip2,rake2` are the two double-couple nodal planes, in degrees. The physical rupture plane is ambiguous without independent evidence. `solution_type,solution_time` preserve the O, S or Q designation and UTC solution timestamp when available. `centroid_lat,centroid_lon,centroid_depth_km` describe the centroid independently of the reference origin.

## Reproduction

Run from this directory with Python 3.10 or later. Only the Python standard library is required.

```bash
while IFS=$'\t' read -r file url; do curl -fLsS "$url" -o "$file"; done < sources.tsv
python prepare.py
python prepare_legacy.py
python check.py gcmt.csv
python check.py gcmt_legacy.csv
sha256sum -c SHA256SUMS
```

## Attribution

Global Centroid Moment Tensor Project, https://www.globalcmt.org/. Dziewonski, Chou and Woodhouse (1981), https://doi.org/10.1029/JB086iB04p02825. Ekström, Nettles and Dziewonski (2012), https://doi.org/10.1016/j.pepi.2012.04.002.
