# Next authorized public-receipt acquisition contract (not executed)

[GH Archive](https://www.gharchive.org/) provides an independently collected public GitHub Events timeline; its [BigQuery schema](https://github.com/igrigorik/gharchive.org/blob/master/bigquery/schema.js) retains serialized original event payload. In contrast, ClickHouse's [flattening transformation](https://ghe.clickhouse.tech/) extracts head_sha from payload.pull_request.head.sha and commit_id from payload.comment.commit_id, not payload.head of PushEvent. Do not match flattened head_sha to NCEDC catalog commit.

A user-authorized BigQuery execution project, or equivalent independently authorized server-side query service, is required. This environment does not have such a query connector/project. Public read permission to dataset metadata does not grant billing/compute permission. No query of BigQuery executed here. A future source steward could freeze the following **metadata-only** query and collect original public events with verifiable provenance; do not request actor records or raw event payloads. Exact per-date source tables and output scope must be checked before interpretation. This is not proof every daily push was captured; a missing day or failed source cannot be treated as zero reports.

```sql
SELECT
  id AS event_id,
  repo.name AS repo_name,
  public,
  created_at,
  JSON_VALUE(payload, '$.ref') AS ref,
  JSON_VALUE(payload, '$.head') AS head_sha,
  JSON_VALUE(payload, '$.before') AS before_sha
FROM `githubarchive.day.*`
WHERE ((_TABLE_SUFFIX BETWEEN '20240701' AND '20240826')
    OR (_TABLE_SUFFIX BETWEEN '20250101' AND '20250226'))
  AND type = 'PushEvent'
  AND repo.name = 'NCEDC/NCSS-catalogs'
  AND public = TRUE
  AND JSON_VALUE(payload, '$.ref') = 'refs/heads/master'
  AND EXTRACT(HOUR FROM created_at AT TIME ZONE 'UTC') < 12
ORDER BY created_at, event_id
```

Return only these metadata fields. Match actual head SHA against the exact immutable commit/tree inventory, require same UTC day/time and commit clock <= independent event server time < noon, authenticate capture evidence (including raw source record hash only via authorized steward), validate completeness and scope independently and keep all missing dates. No earlier-day fallback under V5.115. A public push may prove earlier public availability but cannot prove content completeness or first arrival timestamps of each individual event; blob contents, canonical alias/revision eligibility and separate independent reference inventory still need authorized source provenance.

The V5.115 development gap Aug 11 is real for the Git metadata proxy and remains unresolved by this route. A future separately preregistered complete calendar or explicit missing-vintage interval-censoring design may be justified without inspecting outcomes; do not repair the fixed failed V5.115 gate by dropping a day. An actual new occurrence assessment additionally requires disjoint prior reservation geometry and time, independent calibration, matched original forecast and causal information. No source content or forecast observations scored.
