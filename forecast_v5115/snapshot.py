"""NCEDC catalog snapshot *commit metadata* audit, never read catalog blobs.

Inputs are GitHub commit-list metadata sanitized to identities and UTC clocks.
A Git commit time is not a proven original public receipt. No network in this
module; the frozen connector requests and tree identity selection are external.
"""
from datetime import date, datetime, time, timedelta, timezone
from hashlib import sha256
import json
import re
from pathlib import Path
import argparse

HEAD = "514b3bde75fadad773bbb38c880a3a25fa0671c2"
API = "https://api.github.com/repos/NCEDC/NCSS-catalogs"
BLOCKS = (
    ("development", "2024-07-01", "2024-08-25", "2024-06-30", "2024-08-26"),
    ("validation", "2025-01-01", "2025-02-25", "2024-12-31", "2025-02-26"),
)
UTC = timezone.utc

def commit_url(block):
    _, _, _, since, until = block
    return (f"{API}/commits?sha={HEAD}&since={since}T00:00:00Z"
            f"&until={until}T23:59:59Z&per_page=100&page=1")

def gitsha(v):
    if not isinstance(v, str) or not re.fullmatch(r"[0-9a-f]{40}", v):
        raise ValueError("invalid Git SHA")
    return v

def clock(v):
    if not isinstance(v, str) or not re.fullmatch(
            r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z", v):
        raise ValueError("expected strict UTC Git timestamp")
    return datetime.strptime(v, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)

def sanitized_entry(raw):
    """Only access explicitly allowlisted metadata fields; never access patch."""
    if not isinstance(raw, dict) or not isinstance(raw.get("commit"), dict):
        raise ValueError("not a commit-list entry")
    c = raw["commit"]
    p = raw.get("parents")
    if not isinstance(p, list) or len(p) != 1:
        raise ValueError("nonlinear commit history")
    verify = c.get("verification", {}).get("verified")
    if type(verify) is not bool:
        raise ValueError("missing verification state")
    v = {
        "sha": gitsha(raw["sha"]), "tree": gitsha(c["tree"]["sha"]),
        "parent": gitsha(p[0]["sha"]), "author": c["author"]["date"],
        "committer": c["committer"]["date"], "signature_verified": verify,
    }
    if clock(v["author"]) > clock(v["committer"]):
        raise ValueError("author clock after committer clock")
    return v

def audit(block, rows):
    if block not in BLOCKS:
        raise ValueError("unknown frozen block")
    if not isinstance(rows, list) or not 0 < len(rows) < 100:
        raise ValueError("empty or potentially paginated commit list")
    name, first, last, since, until = block
    start = date.fromisoformat(first)
    end = date.fromisoformat(last)
    low = clock(since+"T00:00:00Z")
    high = clock(until+"T23:59:59Z")
    if len({r["sha"] for r in rows}) != len(rows):
        raise ValueError("duplicate commit")
    expected = {"sha","tree","parent","author","committer","signature_verified"}
    for r in rows:
        if set(r) != expected or type(r["signature_verified"]) is not bool:
            raise ValueError("unexpected sanitized fields")
        for k in ("sha","tree","parent"):
            gitsha(r[k])
        if not low <= clock(r["committer"]) <= high or clock(r["author"]) > clock(r["committer"]):
            raise ValueError("invalid commit chronology or outside query range")
    ordered = sorted(rows, key=lambda r: clock(r["committer"]))
    if any(clock(a["committer"]) >= clock(b["committer"]) or a["sha"] != b["parent"]
           for a,b in zip(ordered, ordered[1:])):
        raise ValueError("noncontiguous or tied commit history")
    digest = sha256(json.dumps(ordered, sort_keys=True, separators=(",",":")).encode()).hexdigest()
    selected = []
    gaps = []
    multiple = []
    ties = 0
    late = 0
    for day_i in range((end-start).days+1):
        d = start + timedelta(days=day_i)
        issue = datetime.combine(d, time(12), tzinfo=UTC)
        day_entries = [r for r in ordered if clock(r["committer"]).date() == d]
        tied = sum(clock(r["committer"]) == issue for r in day_entries)
        ties += tied
        late += sum(clock(r["committer"]) > issue for r in day_entries)
        ready = [r for r in day_entries if clock(r["committer"]) < issue]
        if not ready:
            gaps.append(d.isoformat())
            selected.append({"day":d.isoformat(),"commit":None,"tree":None,"clock":None})
            continue
        if len(ready) > 1:
            multiple.append(d.isoformat())
        r = ready[-1]
        selected.append({"day":d.isoformat(),"commit":r["sha"],"tree":r["tree"],
                         "clock":r["committer"]})
    return {
        "block": name, "url": commit_url(block), "commit_metadata_sha256": digest,
        "returned_commit_count": len(rows), "signature_verified_count": sum(r["signature_verified"] for r in rows),
        "required_daily_slots": len(selected), "covered_slots": len(selected)-len(gaps),
        "gap_days": gaps, "multiple_preissue_days": multiple, "exact_noon_ties": ties,
        "after_noon_commits": late, "all_same_day_slots_covered": not gaps,
        "selected": selected, "public_availability_proven": False,
        "clock_semantics": "Git committer UTC proxy only",
    }

def boundary_tree(result, commit_day, root, annual_tree):
    """Validate metadata paths; neither blob contents nor publication proof."""
    if commit_day not in (result["selected"][0]["day"],result["selected"][-1]["day"]):
        raise ValueError("not a frozen boundary")
    row = next(r for r in result["selected"] if r["day"] == commit_day)
    if row["tree"] is None:
        raise ValueError("missing boundary slot")
    if gitsha(root["sha"]) != row["tree"] or root.get("truncated") is not False:
        raise ValueError("wrong or truncated root")
    dirs = [x for x in root["tree"] if x["path"] == "EHP_CSV"]
    if len(dirs) != 1 or dirs[0]["type"] != "tree":
        raise ValueError("missing unique EHP_CSV directory")
    directory = gitsha(dirs[0]["sha"])
    if gitsha(annual_tree["sha"]) != directory or annual_tree.get("truncated") is not False:
        raise ValueError("wrong or truncated annual tree")
    path = commit_day[:4]+".ehpcsv"
    files = [x for x in annual_tree["tree"] if x["path"] == path]
    if len(files) != 1 or files[0]["type"] != "blob":
        raise ValueError("missing unique annual blob")
    f = files[0]
    if type(f.get("size")) is not int or f["size"] <= 0:
        raise ValueError("invalid annual blob size")
    return {"day":commit_day,"commit":row["commit"],"tree":row["tree"],
            "directory":directory,"basename":path,"blob":gitsha(f["sha"]),"bytes":f["size"],
            "blob_content_accessed":False}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="external sanitized commit-list metadata JSON")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = json.loads(args.input.read_text())
    if set(rows) != {b[0] for b in BLOCKS}:
        raise ValueError("wrong blocks")
    results = [audit(b,rows[b[0]]) for b in BLOCKS]
    args.output.write_text(json.dumps({"status":"metadata_proxy_only",
        "pinned_head":HEAD,"blocks":results,"actual_calibration_score":None,
        "catalog_values_accessed":False},sort_keys=True,indent=2)+"\n")

if __name__ == "__main__":
    main()
