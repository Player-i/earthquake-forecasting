"""Offline metadata-only proof of universal protected-time blockage.

No network functions. Missing sealed geometry is never treated as disjoint.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DAY = 86_400_000
WEEK = 7 * DAY
PINS = {
    "results/v5.43/manifest.csv": "53fc07dc11b1ac5b103a38b15a760795694e007e235af8c4322e0c44d3fab327",
    "results/v5.43/aliases.csv": "e5d3fe6fe2ff16a42ccc74d58461bf02627fb3ce70a156ad0301c4d77b0d33ad",
    "results/v5.66/manifest.csv": "ed8ddfbc73a22c3b0f4cb360e52508c5d7308bb42ce57bc1154f659de0e28ab8",
    "results/v5.66/screen.csv": "4f1c3c27bbc2fd704b902fe412fe59986f63d0296a8b7f0eb91930bcbd126f76",
    "forecast_v525/PROTOCOL.md": "9c55a835d0669f63a8e3b451a3accd3e1eea8c154454535b1b3c30976e799021",
}
ARCHIVE = "af28c492ab520c9f43a7a98c9cf2d65ef67b8a149c4bf20dcd47991fb83e4b65"
ARCHIVE_URL = ("https://github.com/azaho/sci-archive1/releases/download/sci-06/"
               "06f1084f1a744733582e3a63a15947e064177f533a4b86e4f26b2d410d2df3b2.zip")


def ms(date):
    return int(pd.Timestamp(date, tz="UTC").value // 1_000_000)


START = ms("2026-11-12 08:00")
AS_OF = ms("2026-12-23 13:00")
END = AS_OF - 28 * DAY
SEALED_525_START = ms("2026-12-18")


def checked(path, digest):
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Changed locked source: {path.name}")
    return path


def merge_clipped(intervals, start, end):
    """Union of half-open intervals clipped to a fixed calendar band."""
    if start >= end:
        raise ValueError("Invalid calendar")
    ordered = sorted((max(a, start), min(b, end)) for a, b in intervals
                     if a < b and a < end and b > start)
    out = []
    for a, b in ordered:
        if not out or a > out[-1][1]:
            out.append([a, b])
        else:
            out[-1][1] = max(out[-1][1], b)
    return out


def possible_free_week(intervals, start, end, horizon=WEEK):
    """Exists a whole horizon inside band not overlapping any interval?"""
    if horizon <= 0:
        raise ValueError("Invalid horizon")
    prev = start
    for a, b in merge_clipped(intervals, start, end):
        if a-prev >= horizon:
            return True
        prev = b
    return end-prev >= horizon


def run(data, root=ROOT):
    paths = {k: checked(root/k, v) for k, v in PINS.items()}
    p = pd.read_csv(paths["results/v5.43/manifest.csv"],
                    usecols=["event", "vid", "t0", "status"])
    a = pd.read_csv(paths["results/v5.43/aliases.csv"], usecols=["vid", "aliases"])
    p = p[p.status.eq("ok")].copy()
    if len(p) != 9 or p.vid.nunique() != len(p) or a.vid.nunique() != len(a):
        raise ValueError("Sealed cohort changed")
    if set(p.vid) != set(a.vid) or a.aliases.isna().any():
        raise ValueError("Incomplete protected alias inventory")
    if p.t0.isna().any() or (p.t0 % 1000 != 0).any():
        raise ValueError("Invalid protected clocks")
    p["t1"] = p.t0 + WEEK
    v = pd.read_csv(checked(data/"versions_qc.csv.gz", ARCHIVE),
                    usecols=["vid", "cat_end", "reg_lat", "reg_lon", "reg_radius"],
                    low_memory=False)
    if v.vid.duplicated().any():
        raise ValueError("Duplicate archive product IDs")
    # No original V5.43 archived version exists; don't trust a different
    # update's geometry, preferred epicenter or a later technical version.
    matches = p.vid.isin(v.vid)
    if matches.any():
        raise ValueError("Different geometry availability: freeze new protocol")
    active = p[(p.t0 < END) & (p.t1 > START)].sort_values(["t0", "vid"])
    union = merge_clipped(active[["t0","t1"]].itertuples(index=False, name=None), START, END)
    if union != [[START, END]] or possible_free_week(union, START, END):
        raise ValueError("No universal blockage proof; new protocol required")
    later = pd.read_csv(paths["results/v5.66/manifest.csv"], usecols=["t0","t1"])
    if later.empty or later.t0.isna().any() or later.t0.min() < END:
        raise ValueError("Later protected reservation intersects the fixed calendar")
    screen66 = pd.read_csv(paths["results/v5.66/screen.csv"], usecols=["t0","status"])
    if int(screen66.loc[screen66.status.eq("ok"), "t0"].min()) != int(later.t0.min()):
        raise ValueError("V5.66 reservation mismatch")
    if SEALED_525_START < END:
        raise ValueError("V5.25 protected calendar intersects")
    rows = [dict(event=str(r.event), vid=str(r.vid), t0=int(r.t0), t1=int(r.t1),
                 original_geometry="unavailable_from_pinned_metadata")
            for r in active.itertuples()]
    return {
        "status": "blocked_missing_protected_geometry",
        "source_pins": PINS,
        "archive": {"url": ARCHIVE_URL, "versions_qc_sha256": ARCHIVE,
                    "last_catalog_end_ms": int(v.cat_end.max()),
                    "v543_exact_vid_matches": int(matches.sum())},
        "calendar": {"as_of": AS_OF, "start": START, "end": END,
                     "horizon_ms": WEEK, "maturity_ms": 28*DAY},
        "v543_accepted_protected_rows": len(p),
        "v543_active_geometry_unknown": rows,
        "clipped_unknown_geometry_union": union,
        "free_week_without_time_overlap": False,
        "v566_min_start_ms": int(later.t0.min()),
        "v525_calendar_start_ms": SEALED_525_START,
        "certifiable_new_forecast_windows": 0,
        "true_geometry_disjoint_candidates": None,
        "candidate_issue_pair_requests": 0,
        "protected_payload_requests_in_frozen_screen": 0,
        "target_catalog_requests": 0,
        "score": None,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    args = p.parse_args()
    print(json.dumps(run(args.data), sort_keys=True, indent=2))
