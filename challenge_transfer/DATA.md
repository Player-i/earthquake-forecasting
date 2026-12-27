# GeoNet input and attribution

[geonet.csv](geonet.csv) is an extract of the [GeoNet Aotearoa New Zealand
Earthquake Catalogue](https://doi.org/10.21420/0S8P-TZ38). © Earth Sciences
New Zealand. The catalog extract is provided under the
[Creative Commons Attribution 3.0 New Zealand licence](https://creativecommons.org/licenses/by/3.0/nz/).
We thank the GeoNet programme and its sponsors NHC, Earth Sciences NZ,
LINZ, NEMA and MBIE for providing these data. See the
[GeoNet data policy and disclaimer](https://www.geonet.org.nz/policy).
The analysis and conclusions are ours. GeoNet has not endorsed them.

We retrieved the [QuakeSearch CSV](https://quakesearch.geonet.org.nz/csv?bbox=164,-48,180,-34&minmag=4&startdate=2000-01-01&enddate=2026-01-01)
on 12 December 2026. The response had 7,736 rows. We took the 7,606
classified as earthquakes. The [extraction script](geonet.py) selects
records as described in the [protocol](PROTOCOL.md), orders them by UTC
origin, keeps the public ID and coordinates, and rounds magnitudes to tenths
after the raw magnitude cutoff. Coordinates retain the original double
precision with redundant decimal digits removed. We excluded no records
on the basis of depth, magnitude type, evaluation method or evaluation status.

GeoNet supplies [preferred solutions](https://www.geonet.org.nz/data/types/eq_catalogue),
which it may revise. The pinned input permits offline refits even if the
query changes. To check a current response or a copy of the original CSV
from the project root, run one of the following commands.

```bash
python -m challenge_transfer.geonet
python -m challenge_transfer.geonet --raw /path/to/original.csv
```

| File | SHA-256 |
|---|---|
| Original response | `91dc86ca05931c6e9c6c7e54ec3ecbd65ca9e71744894965343d7472e229766e` |
| Included extract | `83a4dbb50dd0701c0d65768dd8c15b26b3c35a1ba3f2cdc3554b26792a2b2bcb` |
