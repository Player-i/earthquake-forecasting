# Australian region · Geoscience Australia via AusPass

The [AusPass FDSN service](https://auspass.edu.au/fdsnws/event/1/query) supplies the events. The training records identify Geoscience Australia as contributor and GA (via ANU) as author. We used the separate AusPass monthly files in [TheShelterApp/earthquakes-feed](https://github.com/TheShelterApp/earthquakes-feed), before that archive combines reports from different providers.

Credit goes to Geoscience Australia and AusPass — Australian Passive Seismic Server (ANU). The mirror's [provider registry](https://github.com/TheShelterApp/earthquakes-feed/blob/42873a1330f3ae0de05ec2ba7cb19e5674eb7ee5/providers/registry.json) lists AusPass under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We selected a region, filtered and deduplicated events, changed field names and created two chronological extracts.

## Reproduction

Run `python acquire.py` with pandas and PyArrow. The build used pandas 3.0.5 and PyArrow 22.0.0. The script verifies the [pinned index](https://raw.githubusercontent.com/TheShelterApp/earthquakes-feed/beeeb1a341911021d4ff465f280321864702bbc9/knowledge/index/history.json) against SHA-256 `eed39d0cd90bac66007743ef1d3e9c82ce964518b0e2970adca25a71c079280c`, then verifies each source file against its index checksum. It caches the index in `history.json` and raw files in `auspass/`.

The index covers every calendar month from January 2000 through December 2022 with no minimum magnitude imposed on the original query. The parser checks month boundaries, provider, monthly file headers and row counts against the index. Complete query windows do not establish that the network detected every earthquake. These are retrospective catalog records and revisions can differ from real-time estimates.

## Selection

- Training runs from 1 January 2000 to 31 December 2016 UTC and contains 1,243 events. The assessment interval runs from 1 January 2017 to 31 December 2022 UTC. The script processes the later interval without reporting event statistics.
- The inclusive box from 45°S to 12°S and 110°E to 155°E isolates the Australian region within a catalog that also includes distant earthquakes. It includes offshore areas and cuts off the far north. It is an approximate regional boundary.
- Keep records marked earthquake or without an event type, with complete coordinates, depth from −5 to 700 km inclusive and reported magnitude ≥2.95. Preserve the source magnitude without converting scales. Training uses predominantly MLa with some mb, Mwp and ms.
- Collapse identical tuples of origin time, latitude, longitude, depth and magnitude, retaining the lexicographically first provider ID. This removes four training duplicates with different IDs.
- The Parquet rows are sorted by `t`, then `id`. The identifier carries the `auspass:` prefix. Time is the integer FDSN origin time in UTC epoch milliseconds from `eventTimeMs`. Latitude and longitude are in degrees, depth is in km and magnitude is dimensionless. These four fields are float64.
