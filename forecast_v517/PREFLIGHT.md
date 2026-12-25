# V5.17 · The March 15 week fails the label freshness rule

The [frozen protocol](PROTOCOL.md) requires a label release within
36 hours strictly before each weekly deadline. On the [December 16
SCEDC history](https://github.com/SCEDC/SCEDC-catalogs/commit/5dc6087fe67470bcac3464d3f605d580c6abaf77),
41 of 46 deadlines had elapsed. One already fails. Five deadlines remained
pending. This audit read only Git commit metadata. No forecast scores
were calculated.

The March 15–21, 2026 week has a deadline of April 19, 00:00 UTC.
The [April 15 parent](https://github.com/SCEDC/SCEDC-catalogs/commit/fa4a26d13862e6100a9620bb1369f635c5cda94d)
was committed at 23:00:02 UTC. It was 262,798 seconds old at the
deadline, or 72 hours, 59 minutes and 58 seconds. Its [immediate
successor](https://github.com/SCEDC/SCEDC-catalogs/commit/611dbea673c0ed0ea9fa0fb243ea445466e7bf73)
was committed April 19 at 23:00:02 UTC, after the deadline.

The 96-hour allowance applies only to forecast inputs. The full V5.17
comparison is blocked on this history even after January 17, 2027.
Retain the original protocol and sealed scoring gate. Any relaxed rule
requires a separately frozen analysis.

## Reproduce from the repository root

```bash
out=$(mktemp -d)
git clone --filter=blob:none --no-checkout https://github.com/SCEDC/SCEDC-catalogs.git "$out/archive"
python -m forecast_v517.preflight "$out/archive"
python -m pytest -q forecast_v517
```

The audit follows the pinned first-parent chain and runs the original
release selector on elapsed deadlines only. A passing timestamp alone
does not establish catalog integrity or publication time.
