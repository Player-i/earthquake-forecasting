"""Reference probabilities before blind corrections. One fixed weight across thresholds."""
from adaptive.search import verify_model as previous
from .forward import Q,T
from . import controls,local01,local05
from .data import valid,check,binary

def prior(x,y,z):
    weights=previous()['weights']
    check(set(weights)=={'parent','a01','a05'},'Wrong prior')
    v=z[Q].values*weights['parent']
    for tag,method in [('a01',local01),('a05',local05)]: v+=weights[tag]*method.predict(x,y,z)
    return valid(v,len(z))
def initial(x,y,z):
    part=controls.fit(x,binary(y),z,T,'full')
    return valid(.5*part+.5*prior(x,y,z),len(z))
