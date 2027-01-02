# V5.120 — no eligible panel; catalog-cutoff gate hardened

Metadata-only audit on 2027-01-01 found no new scoreable panel. V5.43 is not
mature until 2027-01-10 04:00 UTC. V5.66 is not mature until 2027-02-11 02:00
UTC and overlaps the sealed V5.25 reservation, which remains sealed until
2027-05-06. V5.77/V5.91 are examined or archive-transfer panels and are not
independent replications.

V5.120 adds the leakage regression `catalog_cutoff_ms <= index_ms` and requires
explicit receipt-evidence identity/hash fields. Four synthetic gate tests pass.
The result remains `necessary_metadata_candidates_only`; no payload, catalog,
label, weight, or target value was opened, and no likelihood multiplier is
reported.
