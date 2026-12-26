# V5.99 — Frozen calibration identity diagnostic (no target access)

V5.98 stopped at `calibration duplicate or empty identity`, after its native-mask and rate-support gates. The score remains uncomputed and assessment targets have not been acquired. This separate diagnostic opens only the exact immutable pre-assessment calibration artifact already verified in V5.96, `GeoNet_catalog2021.txt` (618952 bytes, MD5 9b485477df7a38e958c10fcf5048aaf4, Git blob 7e1ab0dc36dcadca61e4856a0eecc5c874aa1cf9). No rates, assessment catalog, target selection, calibration eligibility count, or likelihood evaluation. The V5.98 failure remains intact.

The original pinned publication script's column 0 is treated as an alleged identity, not assumed valid by this diagnostic. For the entire archived file, report only field names, row-shape consistency, counts of nonblank file rows, distinct nonempty ID tokens, empty-ID rows, repeated nonempty IDs and their participating row counts, exact duplicate full rows, repeated nonempty ID groups categorized as all identical versus differing full rows, and repeated groups categorized by equality/difference of the physical event tuple time/latitude/longitude/depth/magnitude. Also report whether all nonempty IDs use one common token (a possible placeholder); never report its value. Count distinct physical tuples and duplicate participating rows using exact Decimal-normalized fields, no rounding; all rows, regardless of eligibility or calibration/assessment dates. If a physical field cannot be interpreted numerically, count malformed rows without revealing content. Never print or commit any row, ID value, physical tuple, rate, or calibration event inventory. No acquisition or modification of data. No inference that one record per tuple is automatically correct; diagnosis only. Any successor deduplication policy needs its own independently justified protocol lock before evaluation.

After committing this protocol/code, use:
```
python -m unittest forecast_v599.test_diagnose
python -m forecast_v599.diagnose /tmp/v596-source-cache /tmp/v599-calibration-diagnostic.json
```
Commit only the aggregate JSON. Fail closed if source byte identity, external cache or output path fails.
