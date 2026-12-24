# V5.78 — Source-only daily-unit provenance checkpoint (blocked)

[Locked protocol](https://github.com/Player-i/earthquake-forecasting/commit/b28ee13bfb332625385e988ababd097880670ee2) · [Source access and conditional arithmetic ledger](source_audit.json)

No scoring or target access took place. The independent CSEP archive's
derived viewer totals remain inadmissible as original forecast-window
count integrals. This checkpoint retrieved **23 of 25** allowlisted
source/metadata objects, all 14 successful raw files matching their
pinned SHA-256 digests. Both exporter requests returned HTTP 404 due
to a path transcription error in the frozen allowlist:
`floatcsep/postprocess/web_export.py` should be
`floatcsep/postprocess/web/export.py` (the latter is recorded in the
V5.76 access ledger). This is a reproducibility failure, not evidence
for or against the model. No complete locked source-chain claim is
made.

The nonrecursive Git metadata checks succeeded. The early and later
California source commits reference identical models.yml Git blob
`e9a1dcd995983bdf89364e65e1bf325c23bf40df`, matching the stated source
pin. The derived dashboard commit contains neither models.yml nor
config.yml under california-td. It therefore does not establish the
runtime settings used for the derived output.

The synthetic arithmetic test shows that if the documented unit
configuration is used as stated, a non-leap one-day forecast is
multiplied by 1/365, whereas unit=None gives identity. Four-decimal
rounding then corresponds to an inverse interval width of 0.0365
expected events in the toy example. A toy Poisson rate factor 0.95
has log-gain +0.0237067 versus −0.0510878 after inappropriate 1/365
scaling for one synthetic count, illustrating why a common scale
factor cannot just be ignored. **These are not assessment
measurements.**

Tests: all 18 synthetic tests passed. Offline replay reproduced the
blocked status, Git identities and synthetic values; the two missing
exporters predictably report missing cached bytes instead of HTTP 404.
No raw source objects or caches are committed.

Next: a separately frozen source-path repair may fetch only the two
correctly located exporters and reuse the successful, authenticated
cached inputs. Even if the source-chain check then passes, the actual
artifact transformation is still blocked until the realized generator
configuration, original forecast rates and artifact-generation linkage
are authenticated.
