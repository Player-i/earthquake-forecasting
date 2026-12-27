"""V5.99 aggregate identity diagnostic; only the pinned historical catalog."""
import argparse
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path
from forecast_v596.prepare import source_bytes, need

def diagnostic(raw):
    lines=raw.decode("utf-8-sig").splitlines()
    need(len(lines)>1,"empty calibration catalog")
    header=lines[0].split("\t")
    need(len(header)>=14,"original tab schema missing")
    ids=defaultdict(list); rows=Counter(); tuples=Counter(); malformed=0; mismatch=0; empty=0; n=0
    for line in lines[1:]:
        if not line.strip():continue
        n+=1
        parts=line.split("\t")
        rows[line]+=1
        if len(parts)!=len(header):
            mismatch+=1
            continue
        ident=parts[0].strip()
        physical=None
        try:
            physical=tuple(Decimal(parts[i].strip()) for i in (1,2,3,13,11))
            if not all(v.is_finite() for v in physical):raise ValueError()
        except (InvalidOperation,ValueError):
            malformed+=1;physical=None
        if physical is not None:tuples[physical]+=1
        if ident:ids[ident].append((line,physical))
        else:empty+=1
    repeated=[v for v in ids.values() if len(v)>1]
    identical=sum(len({r for r,_ in v})==1 for v in repeated)
    tuple_identical=sum(all(t is not None for _,t in v) and len({t for _,t in v})==1 for v in repeated)
    tuple_conflict=sum(len({t for _,t in v if t is not None})>1 for v in repeated)
    def duplicates(c):
        return {"distinct":len(c),"duplicate_groups":sum(v>1 for v in c.values()),
                "duplicate_participating_rows":sum(v for v in c.values() if v>1),
                "extra_rows_beyond_one_per_key":sum(v-1 for v in c.values())}
    return {"status":"calibration_identity_diagnostic_complete","diagnostic_only":True,
            "target_payload_read":False,"rate_payload_read":False,"calibration_eligibility_count":None,
            "assessment_score":None,"source_sha256":hashlib.sha256(raw).hexdigest(),"header_fields":header,
            "header_width":len(header),"nonblank_data_rows":n,"row_width_mismatches":mismatch,
            "physical_numeric_malformed_rows":malformed,"empty_ID_rows":empty,"distinct_nonempty_IDs":len(ids),
            "single_common_nonempty_ID_token":len(ids)==1,"repeated_nonempty_ID_groups":len(repeated),
            "repeated_nonempty_ID_participating_rows":sum(map(len,repeated)),
            "nonempty_ID_groups_all_rows_identical":identical,
            "nonempty_ID_groups_full_row_conflict":len(repeated)-identical,
            "nonempty_ID_groups_equal_complete_physical_tuple":tuple_identical,
            "nonempty_ID_groups_conflicting_physical_tuple":tuple_conflict,
            "nonempty_ID_groups_unresolved_physical_tuple":len(repeated)-tuple_identical-tuple_conflict,
            "full_exact_line_groups":duplicates(rows),"physical_tuple_groups":duplicates(tuples)}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache",type=Path);p.add_argument("output",type=Path);a=p.parse_args()
    for x in (a.cache,a.output.parent):
        need(x.is_absolute() and x.resolve()==x,"external real path required")
        need(Path(__file__).resolve().parents[1] not in (x,*x.parents),"external path required")
    need(not a.output.exists() and not a.output.is_symlink(),"fresh output required")
    raw=source_bytes(a.cache/"GeoNet_catalog2021.txt")
    result=diagnostic(raw)
    with a.output.open("x") as f: json.dump(result,f,indent=2,sort_keys=True,allow_nan=False);f.write("\n")
    print(result["status"])
if __name__=="__main__":main()
