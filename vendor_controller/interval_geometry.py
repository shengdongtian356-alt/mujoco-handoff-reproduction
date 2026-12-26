"""Outward-rounded atom enclosure, validated against rational reference atoms.
Requires finite normal inputs and correctly rounded binary square root.
"""
import math
import numpy as np

def down(x):return math.nextafter(x,-math.inf)
def up(x):return math.nextafter(x,math.inf)
class I:
    __slots__=('lo','hi')
    def __init__(self,x,hi=None):self.lo=float(x);self.hi=float(x if hi is None else hi)
    @staticmethod
    def of(x):return x if isinstance(x,I) else I(x)
    def __add__(self,x):
        x=I.of(x);return I(down(self.lo+x.lo),up(self.hi+x.hi))
    __radd__=__add__
    def __neg__(self):return I(-self.hi,-self.lo)
    def __sub__(self,x):return self+-I.of(x)
    def __rsub__(self,x):return I.of(x)+-self
    def __mul__(self,x):
        x=I.of(x);p=[self.lo*x.lo,self.lo*x.hi,self.hi*x.lo,self.hi*x.hi]
        if not all(math.isfinite(z) for z in p):raise ValueError('nonfinite arithmetic')
        return I(down(min(p)),up(max(p)))
    __rmul__=__mul__
    def __truediv__(self,x):
        x=I.of(x)
        if x.lo<=0<=x.hi:raise ValueError('interval denominator contains zero')
        return self*I(down(1/x.hi),up(1/x.lo))
    def square(self):
        low=0. if self.lo<=0<=self.hi else down(min(self.lo*self.lo,self.hi*self.hi))
        return I(max(0.,low),up(max(self.lo*self.lo,self.hi*self.hi)))
    def __pow__(self,k):
        if k==2:return self.square()
        if k==3:return self.square()*self
        raise ValueError(k)
    def absolute(self):
        if self.lo>=0:return I(self.lo,self.hi)
        if self.hi<=0:return I(-self.hi,-self.lo)
        return I(0,max(-self.lo,self.hi))
    @staticmethod
    def maximum(a,b):
        a,b=I.of(a),I.of(b);return I(max(a.lo,b.lo),max(a.hi,b.hi))
    @staticmethod
    def minimum(a,b):
        a,b=I.of(a),I.of(b);return I(min(a.lo,b.lo),min(a.hi,b.hi))
    def compatible_lower_sqrt(self):
        # Enclose the existing exact-atom routine's downward binary sqrt,
        # as well as the real sqrt. Requires normal correctly rounded binary
        # sqrt; three extra downward ulps cover input-conversion/adjustment.
        lo=math.sqrt(max(0.,self.lo));hi=math.sqrt(max(0.,self.hi))
        for _ in range(3):lo=down(lo)
        return I(max(0.,lo),up(hi))

def atoms(case,alpha,model='directional_minorant'):
    """Enclose the exact-rational directional atoms; alpha1-alpha exact path.

    Nodes/dimensions are selected from exact zero/nonzero input weights.
    Exclusion of coincident domains is checked with outward rectangle bounds.
    """
    ncar=len(case['x']);plan=case['plan'];pairs=[(i,j,I(1)) for i,j in [(0,1),(0,2),(0,3),(1,2),(1,3),(2,3),(2,4)]]
    if alpha!=1.:pairs += [(j,5,I(1)-I(alpha)) for j in [2,3,4]]
    if alpha!=0.:pairs += [(j,plan['candidate'],I(alpha)) for j in plan['anchors']]
    ed=[q for q in pairs if plan.get('edge_mask') is None or plan['edge_mask'][q[0]][q[1]]]
    nodes=[2,3,4]+[j for j in [5,plan['candidate']] if any(j in [a,b] for a,b,w in ed)]
    active=sorted({j for a,b,w in ed for j in [a,b] if case['radii'][j]>0});dims=[(j,a) for j in active for a in range(2)];ix={j:k for k,j in enumerate(nodes)};n=2*len(nodes)
    half=case.get('halfwidths');assert half is not None,'This prototype only supports the physical rectangle domain'
    A=[[I(0) for _ in range(n)] for _ in range(n)];D=[[[I(0) for _ in range(n)] for _ in range(n)] for k in dims]
    for i,j,w in ed:
        d=[I(case['x'][j][a])-I(case['x'][i][a]) for a in range(2)];s=d[0].square()+d[1].square()
        widths=[I(half[i][a])+I(half[j][a]) for a in range(2)]
        if not any((d[a].lo>widths[a].hi or -d[a].hi>widths[a].hi) for a in range(2)):raise ValueError('rectangle may contain coincident endpoints')
        rem=(widths[0].square()+widths[1].square())/s
        if model=='taylor':
            radius=I(case['radii'][i])+I(case['radii'][j]);lower=s.compatible_lower_sqrt()-radius
            closest=sum(I.maximum(d[a].absolute()-widths[a],I(0)).square() for a in range(2))
            lower=I.maximum(lower,closest.compatible_lower_sqrt())
            if lower.lo<=0:raise ValueError('No positive denominator lower bound')
            cross=d[0].absolute()*widths[1]+d[1].absolute()*widths[0]
            rem=I.minimum(radius.square()/lower.square(),cross*radius/(lower**3))
            P=[[I(a==b)-d[a]*d[b]/s-rem*I(a==b) for b in range(2)] for a in range(2)]
        elif model=='directional_minorant':
            P=[[(I(1)-rem)*(I(a==b)-d[a]*d[b]/s) for b in range(2)] for a in range(2)]
        else:raise ValueError(model)
        contributions=[(A,P)]
        for l,(vehicle,axis) in enumerate(dims):
            if vehicle not in [i,j]:continue
            sign=1 if vehicle==j else -1
            J=[[(-(I(a==axis)*d[b]+d[a]*I(b==axis))/s+2*d[a]*d[b]*d[axis]/s.square())*sign*I(half[vehicle][axis]) for b in range(2)] for a in range(2)]
            contributions.append((D[l],J))
        for target,C in contributions:
            for v,sv in [(i,1),(j,-1)]:
                for z,sz in [(i,1),(j,-1)]:
                    if v not in ix or z not in ix:continue
                    for a in range(2):
                        for b in range(2):target[2*ix[v]+a][2*ix[z]+b]=target[2*ix[v]+a][2*ix[z]+b]+w*sv*sz*C[a][b]
    for a in range(6):A[a][a]=A[a][a]-I(case['floor'])
    def output(rows):
        lo=np.array([[x.lo for x in row] for row in rows]);hi=np.array([[x.hi for x in row] for row in rows]);center=lo+(hi-lo)/2
        error=np.nextafter(np.maximum(center-lo,hi-center),np.inf)
        return center,error,lo,hi
    return output(A),[output(rows) for rows in D],dims
