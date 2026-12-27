# V5.74 · Cross-format provenance of the single IDC mb discrepancy

This is a source-semantic audit, not a rerun, model update, or independent
forecast evaluation. The V5.73 prior ledgers and all reserved periods remain
unchanged. V5.73's original raw cache is not available in this workspace.
Use its pinned access and class ledger, not reconstructed raw observations.
The only target is V5.64 VID `us7000tgb6/1790689098552`, the previously
examined, hash-matched quiet month where the ISC preferred-origin audit yielded
one M4-class report attributed in metadata to IDC and native mb.

## Falsifiable source question

Can ISC's documented ISF output independently confirm that an unqualified mb
magnitude and its linked origin carry the same IDC author, with a positive
class in the exact original cell? Does a fresh XML retrieval identify the same
event/origin/magnitude and reproduce the original payload fingerprint or only
a new vintage? Neither a matching author nor the same report in two encodings
establishes independent observations, verified omissions, or magnitude
equivalence. Do not substitute author for XML agencyID in V5.71's rule.

Source documentation:

* ISC [FDSN event service](https://ftp.isc.ac.uk/fdsnws/event/1/) documents
  format=xml|isf|isf2 in the parameter-query mode, and all origins/magnitudes.
* [ISF 2.1 standard](https://www.isc.ac.uk/standards/isf/download/isf21.pdf),
  pp. 5, 8–11: ISF author fields begin with recognised agency codes, optional
  suffix separated by underscore; linked origins/magnitudes have OrigID and
  authors. Origin time/latitude/longitude/depth precisions are 0.01 s,
  0.0001 degrees, 0.0001 degrees, 0.1 km; magnitude is one decimal.
* [QuakeML model](https://quake.ethz.ch/quakeml/) separates publishing agency
  and author in CreationInfo. [ISC catalogue](https://isc.ac.uk/iscbulletin/search/catalogue/)
  explicitly describes magnitudes computed by a specified author.
* [IDC directory](https://www.isc.ac.uk/cgi-bin/agency-get?agency=IDC) identifies
  the CTBTO International Data Centre. [Original report listing](https://www.isc.ac.uk/cgi-bin/collect?Reporter=IDC)
  reports no original archived reports. [CTBTO IDC](https://www.ctbto.org/our-work/international-data-centre)
  describes member-state secure access to full data and reports.
* [USGS magnitude types](https://www.usgs.gov/programs/earthquake-hazards/magnitude-types)
  and [ComCat terms](https://earthquake.usgs.gov/data/comcat/data-eventterms.php)
  distinguish mb from other preferred scales. [ISC comparison](https://www.isc.ac.uk/docs/papers/download/2006p02/)
  documents historical inter-agency mb differences. No conversion assumed.

## Locked acquisition and decision

1. Read the exact V5.73 access URL for this VID from SHA-pinned ledger and
   change only its literal `format=xml` parameter to `format=isf2`. No other
   query dimensions change. Original cell geometry is from the SHA-pinned
   V5.64 issue manifest. Record request URL, HTTP status, time, byte count
   and SHA-256, including any error class but no raw contents.
2. Require a parseable nontruncated ISF bulletin, event title and unique
   origin IDs per event, every magnitude OrigID resolved, and an explicit
   unqualified mb row with exact IDC origin and magnitude author. Only
   classify earthquakes or unknown event types, and flag unknowns. Require
   positive class robust to output rounding: half-open time interval and
   inclusive depth/spatial limits with half-unit precision margins; spherical
   111.12 km/degree. ISF magnitude rounded to 4.0 or greater has lower
   precision interval at least 3.95. Never replace original magnitudes with
   ISF rounded values. Require one returned event and exactly one qualifying
   pair for the isolated confirmation. Others are ambiguity, missing, or
   disagreement, not a negative truth label.
3. Only if step 2 qualifies, make one fresh request at the original XML URL
   (or use its already stored exact bytes if available externally). This is
   required to pair the two encodings and check the older fingerprint.
   Within same event, require an exact origin agency IDC and magnitude author
   IDC with mb, explicit originID link, preferred origin and magnitude IDs
   matching that pair, exact original-cell membership and M4 class.
   Match the single event and origin ID via trailing numeric identifier
   where both encodings expose one; otherwise require unique pair matching
   rounded time, latitude, longitude, depth and magnitude with the documented
   half-unit tolerances. Contradictory numeric IDs reject, never fall back.
   Require both encodings to qualify and compare XML SHA with the V5.73
   stored fingerprint. If digest changed, report fresh paired provenance
   only. If unchanged, this reproduces the exact prior XML report plus
   cross-format author provenance. Either outcome remains non-independent.
4. HTTP 204/empty, non-200, server error body, ambiguous or unsupported format
   and malformed payload all stop without any negative label or alternate
   query. No expansion, retries, provider substitution, or score. Do not
   retrieve any other V5.73 cell or any reserved target.
5. Store raw responses exclusively outside Git, results aggregate only
   (counts, flags, status, response hashes). A second invocation must use
   the cache; never silently re-fetch or replace it. No original nine-month
   re-score and no model/baseline gain or new uncertainty estimate: this
   isolates source attribution only. Independent completeness/confirmation of
   physical events remains an unsatisfied gate. Preserve V5.73 estimates
   exactly as previously scoped.
