# Public as-issued USGS recheck on December 22, 2026 UTC

No new eligible decision verified. This is a search limitation. There may be later products outside the accessible archives.

* The network tunnel returned HTTP 403 to all 15 direct checks, including USGS ComCat event discovery, the public event feed and both November leads’ metadata and product URLs. These errors do not establish an agency denial or a missing product. See direct.json for the URLs and times.
* GitHub HEAD was unchanged at tjnewton and Lsace. The Indahl repository advanced one commit to df4066e252d023052734515f1e57065c5724673d. Its reproduction kit was unchanged. The public site ZIP checksum changed and the site linked no additional USGS event pages. I excluded the ZIP and outcomes from review. No inference about the ZIP contents follows from its checksum.
* GitHub code search returned 24 matches for the exact earthquake.usgs.gov/product/oaf/ string. Extracting complete US forecast.json URLs from the matching excerpts identified five distinct product codes. All five already appeared in the prior public inventories. Two further literal update-time searches for the November leads returned no hits. Code search is incomplete and does not index all compressed files.
* github.json records the queries, references and links. overlap.py compares only public forecast identifiers and writes the summary shown in overlap.json to stdout. No outcome files, held panels, label joins or scoring were used.

Recover the original update and public index clocks and the paired USGS forecast.json and forecast_data.json files for each candidate before certifying active status and eligibility. The two prior leads remain unresolved.
