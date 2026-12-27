"""Frozen research correction for weekly M4+ probability. Python 3.11+.

Input learned is our original SCEDC30 weekly probability in [0,1] for the
same target. n3 and n4 are nested aftershock counts (raw M >= 2.95, 3.95)
through the cutoff, excluding the mainshock. mag is mainshock magnitude.
age and start measure days since origin to cutoff and week start, respectively.
Training used a 48-hour history and a seven-day window starting at the next
whole UTC hour. This is a calibration layer, requiring a base forecast.
"""
import math

PARAMS = {
  "selection": "8685a3086a2f300b519e88aaf0ab7497539ad6b05c7e403c3ec3f871f8588d12",
  "rows": 2054,
  "meteo": {
    "constant": 0.05830293257401342,
    "no_M4": 0.07106665761435126,
    "cbrt_n3": 0.05261164495318004,
    "cbrt_n4": 0.2501532393329067
  },
  "rare": {
    "constant": -0.6097422432071038,
    "log_odds": -0.335945635758233,
    "log1p_n4": 0.870958350669573,
    "magnitude": -0.09481903321893959
  }
}


def _clip(x):
    return min(1.-1e-6,max(1e-6,x))


def _prob(z):
    return _clip(1./(1.+math.exp(-max(-40.,min(z,40.)))))


def predict(*, learned, n3, n4, mag, age, start):
    """Return probability of at least one M4+ aftershock in the forecast week."""
    if any(isinstance(v,bool) or not math.isfinite(v) for v in (learned,n3,n4,mag,age,start)):
        raise ValueError('Finite numeric inputs required')
    if not (0<=learned<=1 and 3.95<=mag<=10 and 1<age<start
            and n3>=1 and 0<=n4<=n3 and int(n4)==n4 and int(n3)==n3):
        raise ValueError('Expected active sequence, nested counts and valid cutoff')
    def exposure(a,b):
        return ((a+.02)**(-.1)-(b+.02)**(-.1))/.1
    rate=.6/(2.*10.**(.9*(mag-6.)))+exposure(0.,age)/exposure(0.,2.)
    horizon=exposure(start,start+7.)/exposure(0.,2.)
    omori=-math.expm1(-(.6+n4)*math.log1p(horizon/rate))
    p=.25*learned+.75*omori
    odds=math.log(_clip(p))-math.log1p(-_clip(p))
    m=PARAMS['meteo']
    a=_prob(odds+m['constant']+m['no_M4']*(n4==0)+
            m['cbrt_n3']*math.cbrt(n3)+m['cbrt_n4']*math.cbrt(n4))
    r=PARAMS['rare']
    b=_prob(odds+r['constant']+r['log_odds']*odds+
            r['log1p_n4']*math.log1p(n4)+r['magnitude']*mag)
    return .25*p+.25*a+.5*b
