# V5.108 — source-only gate passed, no assessment score

Frozen protocol: 0ae0084f877a6cdb0a7d1f464f9d1ea5d1f54e58. Implementation: 0305de1e943abbf3a6ce84af23cd1ba2d2a144e0. Source and native geometry hashes checked before parsing. The 2016–20 calibration completed without dropping malformed rows: seven exact same-reference-day clock carries in selected records, consistent with the NDK rounded-seconds convention (independent review: [ObsPy 1.4.2 NDK parser](https://github.com/obspy/obspy/blob/1.4.2/obspy/io/ndk/core.py)). Midnight carries, invalid clocks and incompatible records remain rejected.

164 eligible calibration reports over 1,827 days; count prediction shared by all arms is 2.692939244663383 for the November 2024 assessment. Three normalized spatial/magnitude map fingerprints, mask and source checks are recorded in forecast.json. No raw source or maps committed. This is a downsampled tutorial GEAR1-derived normalized reporting proxy (2° native tiles, depth [0,30) km); not original GEAR1 or issued operational forecasts.

17 focused parser/preparation tests passed. The earlier exact final monthly target HEAD receipt remains V5.107's target-head.json. The V5.108 protocol expressly excludes acquisition or parsing of assessment payload; no assessment score or improvement is reported.

Successor V5.109: freeze complete primary scorer, independent arithmetic and agreement checks, target acquisition against the V5.107 receipt, assessment and calibration calendar/mask checks before downloading target data. Evaluate the original three arms unchanged under V5.105/V5.107/V5.108 protocols. This is the new November 2024 assessment within the unexamined global spatial complement, not a second look at a scored panel.
