"""Terminal maturity-slot and public push metadata pilot; no raw source access."""
from datetime import date, timedelta, datetime, time, timezone
import hashlib
import json
from forecast_v5115.snapshot import BLOCKS, audit, clock, HEAD, gitsha

RECEIPT_SHA = "0c6025fc9acb7edccfc6a76225f4c4cedbc93be4d796657c8189f248cb28de52"
REPO = "NCEDC/NCSS-catalogs"
PILOT_DAY = "2025-01-01"
PILOT_HOUR = "https://clickhouse-public-datasets.s3.amazonaws.com/gharchive/original/2025-01-01-9.json.gz"
FIELDS = ("event_id","repo_name","public","created_at","ref","head_sha","before_sha")
PROJECTION_SCHEMA = "id String,type String,repo Tuple(name String),created_at String,public Bool,payload Tuple(ref String,head String,before String)"
PUSH_SQL = ("SELECT id AS event_id,repo.name AS repo_name,public,created_at,payload.ref AS ref,"
            "payload.head AS head_sha,payload.before AS before_sha FROM url('"+PILOT_HOUR+"','JSONEachRow','"+PROJECTION_SCHEMA+"') "
            "WHERE type='PushEvent' AND repo.name='NCEDC/NCSS-catalogs' AND public "
            "AND payload.ref='refs/heads/master' LIMIT 20 SETTINGS input_format_skip_unknown_fields=1 FORMAT JSON")
ENDPOINT = "https://play.clickhouse.com/?user=explorer&query="

def extend(input_data, prior_bytes):
    if hashlib.sha256(prior_bytes).hexdigest() != RECEIPT_SHA:
        raise ValueError("V5.115 receipt hash mismatch")
    prior=json.loads(prior_bytes)
    if prior["pinned_head"] != HEAD or set(input_data)!={b[0] for b in BLOCKS}:
        raise ValueError("wrong V5.115 inputs")
    result=[]
    for b in BLOCKS:
        old=next(x for x in prior["blocks"] if x["block"]==b[0])
        base=audit(b,input_data[b[0]])
        if any(base[k]!=old[k] for k in base):
            raise ValueError("prior clock audit not reproduced exactly")
        d=date.fromisoformat(b[2])+timedelta(days=1)
        cutoff=datetime.combine(d,time(12),tzinfo=timezone.utc)
        candidates=[r for r in input_data[b[0]] if clock(r["committer"]).date()==d and clock(r["committer"])<cutoff]
        selected=max(candidates,key=lambda r:clock(r["committer"])) if candidates else None
        selected_slot={"day":d.isoformat(),"clock":selected["committer"],"commit":selected["sha"],"tree":selected["tree"]} if selected else {"day":d.isoformat(),"clock":None,"commit":None,"tree":None}
        result.append({"block":b[0],"prior_metadata_sha256":base["commit_metadata_sha256"],
            "required_slots":base["required_daily_slots"]+1,"covered_slots":base["covered_slots"]+int(selected is not None),
            "gap_days":base["gap_days"]+([] if selected else [d.isoformat()]),
            "terminal_maturity_slot": selected_slot,
            "public_receipt_authentication":False})
    return result

def classify_push(rows, prior, archive_provenance_attested=False):
    """Necessary exact public push evidence, not exhaustive receipt inventory."""
    if type(rows) is not list or len(rows)>=20:
        raise ValueError("incomplete, wrong or truncated push inventory")
    if type(archive_provenance_attested) is not bool:
        raise ValueError("invalid independent archive evidence assertion")
    expected=next(x for b in prior["blocks"] for x in b["selected"] if x["day"]==PILOT_DAY)
    if (expected["commit"]!="b90b4fc64f10651c9956f0527a47a9001e527923"
            or expected["clock"]!="2025-01-01T09:01:18Z"):
        raise ValueError("wrong frozen pilot boundary")
    matched=[]
    seen=set()
    for row in rows:
        if type(row) is not dict or set(row)!=set(FIELDS):
            raise ValueError("unexpected projected push schema")
        if not isinstance(row["event_id"],str) or not row["event_id"].isdigit() or row["event_id"] in seen:
            raise ValueError("invalid or repeated public event ID")
        seen.add(row["event_id"])
        when=clock(row["created_at"])
        if (row["repo_name"]!=REPO or row["public"] is not True or row["ref"]!="refs/heads/master"
                or when.date().isoformat()!=PILOT_DAY):
            raise ValueError("unexpected event source, branch, public status or date")
        gitsha(row["head_sha"]);gitsha(row["before_sha"])
        if row["head_sha"]!=expected["commit"]:
            continue
        if clock(expected["clock"])<=when<datetime.combine(when.date(),time(10),tzinfo=timezone.utc):
            matched.append(row)
    return {"necessary_exact_head_clock_matches":matched,
            "independent_archive_provenance_attested":archive_provenance_attested,
            "public_receipt_candidates_if_attested":len(matched) if archive_provenance_attested else 0,
            "complete_daily_public_receipt_inventory":False,
            "actual_calibration_score":None}
