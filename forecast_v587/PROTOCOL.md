# V5.87 — Global Quadtree experiment original 2022 release gate

## Question and selection

Find a genuinely new archived, fixed forecast and historical publication
vintage without opening assessment outcomes. The RISE/CSEP Global
Earthquake Forecast Testing Experiment (GEFE) on multi-resolution
quadtree grids has a fixed dated release, version 22.02, published
February 28 2022, DOI 10.5281/zenodo.6305669. The archive record states
that forecast models are held fixed, submitted by their authors, and
aggregated using only pre-2014 data. It names GEAR1, WHEEL, TEAM, KJSS
and SHIFT GSRM2f; the format gives native quadtree spatial and magnitude
cells (example magnitude lower edge 5.95, depth 0–70 km). GEAR1 was
published in 2015 (Bird et al.), but we do not infer exact submitted
artifact identity from that paper. The archived 2022 bytes themselves
are the candidate source, predating the proposed 2023 assessment.

Metadata reconnaissance only: public record and file listing,
https://zenodo.org/records/6305669; University-released CSEP
documentation, and GitLab repository index
https://git.gfz-potsdam.de/csep-group/gefe-quadtree. The official record
lists `gefe-quadtree-main.zip` at 52.4 MB, MD5
`1b1f59e08b0e347a23190b0fa45fc693`, and separately rules PDF at 2.9 MB,
MD5 `94aca4174ac9f9a2c9079f3144078199`. The source's original 0.1-degree
GEAR1 product is substantially larger and not substituted. No forecast
or catalog payload was requested before this freeze. Search results
contained a qualitative model comparison; selection of GEAR1 was
already motivated by its documented 2015 source and availability, not
2023 results. No claim of complete blindness to published research.

Prelock direct Zenodo metadata API and file HEAD failed HTTP 403;
GitLab API 404 and archive URL redirected to sign-in. This gate tests
whether exact release bytes are obtainable despite those metadata
failures. Do not change model, archive version, or source after failure.

## Acquisition only, no assessment

After this protocol and acquisition code are committed, attempt at most
the following two exact direct HTTPS routes, in order; both name the
same frozen file and must have the exact published MD5:
1. https://zenodo.org/records/6305669/files/gefe-quadtree-main.zip?download=1
2. https://zenodo.org/api/records/6305669/files/gefe-quadtree-main.zip/content

Each request has curl max-time 180 s, max-filesize 60,000,000 bytes,
connection timeout 15 s, no redirect, no retries, and external cache
only. Success requires HTTP 200, byte size >1MB and <=60MB, storage
outside Git, exact published MD5, then record SHA-256 and central
directory filenames of the valid ZIP. MD5 is a transport-integrity
fingerprint, not a modern cryptographic signature. Do not extract or
read any member (including rates, catalogs, scripts, README, scores
or target values) in this version. Do not fetch archives containing
2023 assessments; no labels or scores. Record source URLs, status,
hashes and central names only. Delete any incomplete, invalid or
mismatched archive. Never commit raw source/cache.

If the source gate succeeds, separately freeze an allowlisted member
schema provenance protocol. Primary proposed baseline is the GEAR1
N25L11 (moderate N resolution picked without 2023 results) original
2022 archive member, if unambiguously available; no substitution of
grid/model on failure. Possible new independent geography: native
tiles **wholly** within Indian Ocean longitude [40,110), latitude
[-60,15), 2023-01-01 through 2024-01-01 UTC (time after 2022 publication;
disjoint from California/Italy/New Zealand/southwest China geography
and later 2024–26 reserved USGS cohorts; must still verify exact native
tile/depth/magnitude/older cohort intersections before any scoring).
No fractional tile splitting. Require source confirm annual count units
or original fixed horizon with unambiguous annual exposure, exact depth
and bins, complete final magnitude bin and matching authoritative
assessment catalog. Exact dates and native grid/time conventions to be
frozen before assessment access. No tuning on Italy.

For causal calibration, identify a matching official frozen catalog
vintage demonstrably published by 2022-12-31 (not present-day
revised 2022 catalog). If confirmed, apply V5.10-style prior cumulative
count correction with +200 smoothing and [0.6,1.5] bounds, based only
on that vintage and matching baseline exposure, frozen before 2023
assessment; explicit fixed 0.95 and identity controls. If not
confirmed, only no-calibration diagnostic could be considered under
a fresh lock (fixed 0.95 versus identity; no operational/full-ensemble
claim), or report provenance blocker. No assumption of eligibility
here; exact 2022 archive configuration/catalog/forecast identity is
unknown. Separate protocol and implementation before scoring any future
candidate. All earlier panels/ledgers remain unchanged.
