# V5.35 · Operational comparison inventory, 18 December 2026

Only [California](README.md) has a scored comparison here. A paper
describing a system cannot establish the version used in any particular
release. The continuous ETAS comparisons in V5.33–34 have different
targets and information cutoffs.

## New Zealand

The [Hybrid Forecast Tool](https://central.scec.org/publication/12440)
combines models across timescales. Confirm the contributing models and
versions for each release. GeoNet's published probabilities concern
at least one event within each magnitude band. Several bands can be
hit together. They do not define the distribution of the weekly maximum.

| GeoNet product | One-year start as printed | Longitude E, latitude N | M5–5.9 | M6–6.9 | M7+ |
|---|---|---|---:|---:|---:|
| [Canterbury](https://www.geonet.org.nz/earthquake/forecast/canterbury) | 1 Feb 2025 | 171.6 to 173.2, −43.9 to −43.3 | 29% | 4% | <1% |
| [Kaikōura](https://www.geonet.org.nz/earthquake/forecast/kaikoura) | noon 13 Nov 2026 | 171.7 to 175.5, −43.5 to −40.7 | 88% | 28% | 3% |

Canterbury lacks a precise release clock on the table and the last
probability is censored. The Kaikōura year ends in November 2027.
[QuakeSearch](https://www.geonet.org.nz/data/types/eq_catalogue)
provides preferred solutions without origin history. The historical
[Kaikōura example](https://www.gns.cri.nz/our-science/natural-hazards-and-risks/earthquakes/earthquake-forecasting/)
is a lead for weekly products. It does not supply a verified record of
the inputs at issue.

Resume with timestamped original releases, unrounded probabilities,
region and depth definitions, time zone, input cutoffs and matching
as-of catalogs. Freeze eligibility and a fixed-horizon forecast before
looking at outcomes. Integrate over possible future sequences without
feeding the model subsequent observations. Score each band as binary,
keeping dependence within a sequence in paired uncertainty estimates.

## Southwest China

The [CAAFS study](https://doi.org/10.1007/s12145-023-00960-6)
describes an automated aftershock system and human review. It reports
713 cases across China in 2019–21, including only 163 with explicit
largest-aftershock magnitude estimates. A magnitude upper limit has
no specified probability distribution. These national aggregates cannot
score our southwest China sample. The current operational version and
a public archive of original timestamped forecasts remain unverified.

The paper's data availability section names Zhumei Liu and Haikun Jiang
as sources of the study data and code on request. No contact made.
Obtain the original automatic and reviewed outputs separately, exact
release and data cutoff timestamps, magnitude scale, geographic and
time limits, as-of catalogs and outcome definitions including quiet
windows. Verify the actual horizon for each release. Freeze a matched
point-error comparison for point forecasts or coverage and sharpness for
defined bounds. Use log scores only for released probabilities.

## Recheck the source pages

These SHA-256 values identify selected HTML sections, excluding
per-request tokens. Live pages can
change. Inspect any differences before using later versions. Do not
commit downloaded files. The hashes do not certify historical issuance.

~~~bash
work=$(mktemp -d)
cd "$work" || exit 1
for name in canterbury kaikoura; do
  curl -fsSL "https://www.geonet.org.nz/earthquake/forecast/$name" -o "$name.html"
done
curl -fsSL https://link.springer.com/article/10.1007/s12145-023-00960-6 -o caafs.html
sed -n '/<h1 /,/Issued on /p' canterbury.html > canterbury.section
sed -n '/<h1 /,/Forecast for rectangular box/p' kaikoura.html > kaikoura.section
sed -n '/<section data-title="Introduction"/,/data-title="References"/p' caafs.html > caafs.section
sha256sum -c <<'HASHES'
4f6f99d6118b68021a9d1fe272b86515c8f8781b09d9ff7eec122947c1303378  canterbury.section
0d3a1d1f3e29f231d0bb0f771648637a825009a07676c27008e2a308dd61fb06  kaikoura.section
7c301015eb55b27517d72fda713681ac29dd1e06f7a3dac3b1c655b759d331b1  caafs.section
HASHES
~~~
