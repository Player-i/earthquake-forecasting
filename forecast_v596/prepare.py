"""Native CSEP PPE/SUP grid and frozen GeoNet calibration reader.

Only invoke after exact source byte acquisition and its digest ledger are
committed. No assessment acquisition. Scientific contract: 0.1-degree
native lower corners on [0,360) longitude, [0,40) km depth, M>=4.95,
0.1 magnitude increments with an open terminal M>=8.95 bin.
"""
from collections import Counter
from datetime import date, datetime, timezone
from decimal import Decimal as D, ROUND_FLOOR, ROUND_HALF_EVEN
from pathlib import Path
import hashlib
import math

CAL_START=date(2014,1,1); CAL_END=date(2022,1,1)
TOL=D("0.00002"); HALF=D(".05"); MMIN=D("4.95")
MCOUNT=41
FILES={
    "nz5yrppe_c.dat":(14792985,"ce4b8f72f6abad42dabdd0564985806a","afdc1ae39bbe2d30179034bd84ebee41da6d6780"),
    "nz5yrsup_c.dat":(14789634,"8d6f4ace4f668b742a122974f87380e9","e3edb690b19c72560eba841a66bce96bcfbf3dec"),
    "GeoNet_catalog2021.txt":(618952,"9b485477df7a38e958c10fcf5048aaf4","7e1ab0dc36dcadca61e4856a0eecc5c874aa1cf9"),
    "nz.testing.nodes.dat":(107831,None,"c4e876b91c083bb14184826c37c0f69af2c31f8a"),
}
def need(condition,message):
    if not condition:raise ValueError(message)

def source_bytes(path):
    """Retest archive/Git pins, independent of acquisition ledger implementation."""
    path=Path(path)
    need(path.name in FILES and not path.is_symlink(),"unexpected source artifact")
    n,md5,blob=FILES[path.name]; b=path.read_bytes()
    need(len(b)==n,"source byte length")
    need(hashlib.sha1(f"blob {n}\0".encode()+b).hexdigest()==blob,"source Git blob identity")
    need(md5 is None or hashlib.md5(b).hexdigest()==md5,"source archive checksum")
    return b

def as_decimal(x):
    v=x if isinstance(x,D) else D(str(x))
    need(v.is_finite(),"non-finite field")
    return v

def longitude(x):
    x=as_decimal(x)
    need(D(-180)<=x<=D(360),"out-of-domain longitude")
    if x<0:x+=D(360)
    if x==360:x=D(0)
    return x

def lattice10(x):
    x=as_decimal(x)
    k=int((x*10).to_integral_value(rounding=ROUND_HALF_EVEN))
    need(abs(x-D(k)/10)<=TOL,"off-lattice reporting edge")
    return k

def mag_index(x):
    x=as_decimal(x)
    k=lattice10(x-MMIN)
    need(0<=k<MCOUNT,"native magnitude lower edge")
    return k

def parse_nodes(raw):
    """pyCSEP nz_csep_region() treats each 2-column node as a midpoint."""
    out=set()
    for line in raw.decode("ascii").splitlines():
        if not line.strip():continue
        b=line.split();need(len(b)==2,"canonical node schema")
        lon,lat=map(as_decimal,b)
        # Subtract half-cell first, then normalize longitude.
        x=lattice10(longitude(lon-HALF))%3600
        y=lattice10(lat-HALF)
        need(-900<=y<900 and (x,y) not in out,"canonical node bounds or duplicate")
        out.add((x,y))
    need(bool(out),"empty canonical region")
    return out

def parse_native(raw,canonical):
    """Read CSEP ten-column rows; validate geometry, complete bins and flags.

    The v0.5.2 format uses the last magnitude bin as semantic overflow;
    its encoded upper edge is only a terminal convention, nevertheless
    require a common finite upper value >=9.05 and equal between models.
    """
    seen=set(); by_cell=Counter(); flags={}; rates={}; terminal=None
    for line in raw.decode("ascii").splitlines():
        if not line.strip():continue
        vals=line.split();need(len(vals)==10,"CSEP DAT ten-column schema")
        lo,hi,la,ua,z0,z1,ml,mh,rate,flag=map(as_decimal,vals)
        x=lattice10(longitude(lo))%3600; y=lattice10(la)
        need(abs((hi-lo)-D(".1"))<=TOL and abs((ua-la)-D(".1"))<=TOL,"native spatial width")
        need(-900<=y<900 and lattice10(ua)==y+1,"latitude bounds")
        need(lattice10(longitude(hi))%3600==(x+1)%3600,"longitude bounds")
        need(abs(z0)<=TOL and abs(z1-40)<=TOL,"native depth support")
        k=mag_index(ml)
        if k==MCOUNT-1:
            need(mh >= D("9.05")-TOL,"terminal magnitude upper edge")
            if terminal is None:terminal=mh
            need(abs(terminal-mh)<=TOL,"terminal magnitude upper edge inconsistency")
        else:
            need(abs(mh-(MMIN+D(k+1)/10))<=TOL,"native upper edge not ordinary magnitude lattice")
        need(flag in (0,1),"nonbinary CSEP flag")
        cell=(x,y);key=(x,y,k)
        need(key not in seen,"duplicate native bin")
        seen.add(key);by_cell[cell]+=1
        need(cell not in flags or flags[cell]==flag,"inconsistent mask within cell")
        flags[cell]=flag
        r=float(rate);need(rate>=0 and math.isfinite(r),"invalid expected bin count")
        if flag==1:rates[key]=r
    need(bool(seen) and terminal is not None,"empty native model")
    need(all(n==MCOUNT for n in by_cell.values()),"incomplete magnitude coverage")
    need({k for k,v in flags.items() if v==1}==canonical,"native active mask differs from canonical")
    need(len(rates)==len(canonical)*MCOUNT and math.fsum(rates.values())>0,"native active shape")
    return rates,terminal

def native_fingerprint(rates):
    """Digest canonical ordered integer keys and precise parsed float values."""
    h=hashlib.sha256()
    for (x,y,k),v in sorted(rates.items()):
        h.update(f"{x},{y},{k}:{v.hex()}\n".encode("ascii"))
    return h.hexdigest()

def mask_from_rates(rates):
    return {(x,y) for x,y,_ in rates}

def event_key(lon,lat,depth,mag,active_cells):
    """Map both calibration/WFS/QuakeML events into exact reporting bins.

    Half-open spatial cells and the exact Decimal magnitude threshold avoid
    floating-point 'round to nearest M5' or mirrored/dateline conventions.
    """
    lo,la,de,ma=longitude(lon),as_decimal(lat),as_decimal(depth),as_decimal(mag)
    need(-90<=la<=90,"event latitude domain")
    if not (0<=de<40 and ma>=MMIN):return None
    x=int((lo*10).to_integral_value(rounding=ROUND_FLOOR))%3600
    y=int((la*10).to_integral_value(rounding=ROUND_FLOOR))
    if (x,y) not in active_cells:return None
    k=min(MCOUNT-1,int(((ma-MMIN)*10).to_integral_value(rounding=ROUND_FLOOR)))
    return (x,y,k)

def calibration_count(raw,active_cells):
    """Frozen Graham source script columns, independent of NumPy pickle/data loaders."""
    lines=raw.decode("utf-8-sig").splitlines()
    need(len(lines)>1,"empty calibration catalogue")
    header=lines[0].split("\t")
    need(len(header)>=14,"calibration header missing tab schema")
    seen=set(); by_year=Counter()
    for line in lines[1:]:
        if not line.strip():continue
        parts=line.split("\t");need(len(parts)==len(header),"calibration tab row mismatch")
        ident=parts[0].strip()
        need(bool(ident) and ident not in seen,"calibration duplicate or empty identity")
        seen.add(ident)
        t=as_decimal(parts[1]);need(t==t.to_integral_value(),"calibration nonintegral time")
        token=str(int(t));need(len(token)==14,"calibration UTC time shape")
        dt=datetime.strptime(token,"%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
        if CAL_START <= dt.date() < CAL_END:
            key=event_key(parts[3],parts[2],parts[13],parts[11],active_cells)
            if key is not None:by_year[dt.year]+=1
    count=sum(by_year.values())
    need(count>0,"empty eligible calibration cohort")
    return count

def prepare(cache):
    """Returns strict common native rate maps, calibration count, aggregate fingerprint."""
    cache=Path(cache)
    need(cache.is_absolute() and cache==cache.resolve(),"fresh external cache path required")
    canonical=parse_nodes(source_bytes(cache/"nz.testing.nodes.dat"))
    p,pt=parse_native(source_bytes(cache/"nz5yrppe_c.dat"),canonical)
    q,qt=parse_native(source_bytes(cache/"nz5yrsup_c.dat"),canonical)
    need(p.keys()==q.keys() and abs(pt-qt)<=TOL,"PPE/SUP native geometry mismatch")
    n=calibration_count(source_bytes(cache/"GeoNet_catalog2021.txt"),canonical)
    fingerprint={"spatial_cells":len(canonical),"active_space_magnitude_bins":len(p),
                 "terminal_upper_edge":str(pt),"terminal_semantic":"M>=8.95",
                 "canonical_mask_sha256":hashlib.sha256("".join(f"{x},{y}\n" for x,y in sorted(canonical)).encode()).hexdigest(),
                 "PPE_rate_fingerprint_sha256":native_fingerprint(p),
                 "SUP_rate_fingerprint_sha256":native_fingerprint(q),
                 "calibration_count":n,"calibration_start":CAL_START.isoformat(),
                 "calibration_end_exclusive":CAL_END.isoformat(),"calibration_days":(CAL_END-CAL_START).days}
    return p,q,n,fingerprint
