"""Causal, model-derived CA remainder. No assumed global jerk constant.

Analytic interval expressions enclose ground acceleration over reachable state
boxes. Arbitrary admissible future commands are allowed. Parking includes both
the free acceleration and zero. Real-arithmetic enclosure proof is in THEORY.md;
ordinary floating point implementation is NOT a validated interval ODE solver.
"""
import math
import numpy as np
from plant.physics import effort_flow


class I:
    __slots__=('lo','hi')
    def __init__(self,lo,hi=None):
        self.lo=float(lo);self.hi=float(lo if hi is None else hi)
        if self.lo>self.hi:raise ValueError('Reversed interval')
    def __add__(self,b):
        b=as_i(b);return I(self.lo+b.lo,self.hi+b.hi)
    __radd__=__add__
    def __neg__(self):return I(-self.hi,-self.lo)
    def __sub__(self,b):return self+-as_i(b)
    def __rsub__(self,b):return as_i(b)+-self
    def __mul__(self,b):
        b=as_i(b);v=(self.lo*b.lo,self.lo*b.hi,self.hi*b.lo,self.hi*b.hi);return I(min(v),max(v))
    __rmul__=__mul__
    def __truediv__(self,b):
        b=as_i(b)
        if b.lo<=0<=b.hi:raise ValueError('Division interval contains zero')
        return self*I(1/b.hi,1/b.lo)
    def square(self):return I(0 if self.lo<=0<=self.hi else min(self.lo*self.lo,self.hi*self.hi),max(self.lo*self.lo,self.hi*self.hi))
    def sqrt(self):return I(math.sqrt(max(0,self.lo)),math.sqrt(max(0,self.hi)))
    def exp(self):return I(math.exp(self.lo),math.exp(self.hi))
    def tanh(self):return I(math.tanh(self.lo),math.tanh(self.hi))
    def maxabs(self):return max(abs(self.lo),abs(self.hi))
    def hull(self,b):b=as_i(b);return I(min(self.lo,b.lo),max(self.hi,b.hi))
    def sin(self):
        if self.hi-self.lo>=2*math.pi:return I(-1,1)
        vals=[math.sin(self.lo),math.sin(self.hi)]
        a=math.ceil((self.lo-math.pi/2)/math.pi);b=math.floor((self.hi-math.pi/2)/math.pi)
        vals += [(-1.)**j for j in range(a,b+1)]
        return I(min(vals),max(vals))
    def cos(self):return (self+math.pi/2).sin()


def as_i(x):return x if isinstance(x,I) else I(x)


def terrain_intervals(x,y,d,known=None,unknown=(0.,0.)):
    """Known Gaussian/sinusoidal height derivatives; optional survey error.

    A public elevation map may include ALL height components. Rocks are not
    height-field components. With a partial map, unknown must independently
    bound the omitted gradient and Hessian entries; it is not inferred from
    unobserved locations in the simulator.
    """
    if not d['enabled']:return [I(0),I(0)],[[I(0),I(0)],[I(0),I(0)]]
    g=[.12/14*(x/14).cos()*(y/9).sin(),.12/9*(x/14).sin()*(y/9).cos()]
    H=[[-.12/14**2*(x/14).sin()*(y/9).sin(),.12/(14*9)*(x/14).cos()*(y/9).cos()],
       [.12/(14*9)*(x/14).cos()*(y/9).cos(),-.12/9**2*(x/14).sin()*(y/9).sin()]]
    parts=[(d['hill_x'],d['hill_y'],d['hill_sx'],d['hill_sy'],d['hill_height'])]
    parts += [(h['x'],h['y'],h['radius']*.65,h['radius']*.65,h['height']) for h in d['hazards']
              if h['kind']!='rock' and (known is None or h['id'] in known)]
    for cx,cy,sx,sy,a in parts:
        dx=x-cx;dy=y-cy;z=a*(-.5*((dx/sx).square()+(dy/sy).square())).exp()
        g[0]+= -z*dx/(sx*sx);g[1]+= -z*dy/(sy*sy)
        H[0][0]+=z*(dx.square()/sx**4-1/sx**2)
        H[1][1]+=z*(dy.square()/sy**4-1/sy**2)
        v=z*dx*dy/(sx*sx*sy*sy);H[0][1]+=v;H[1][0]+=v
    G,K=unknown
    return [a+I(-G,G) for a in g],[[a+I(-K,K) for a in row] for row in H]


def global_longitudinal_bound(p,d,unknown=(0.,0.)):
    G=.12*math.hypot(1/14,1/9) if d['enabled'] else 0.
    if d['enabled']:
        G+=abs(d['hill_height'])/(math.sqrt(math.e)*min(d['hill_sx'],d['hill_sy']))
        G+=sum(abs(h['height'])/(math.sqrt(math.e)*.65*h['radius']) for h in d['hazards'] if h['kind']!='rock')
    G+=math.sqrt(2)*unknown[0]
    return max(p.force,p.brake)/p.mass+p.rolling*9.81+p.drag*p.speed_max**2/p.mass+9.81*G/math.sqrt(1+G*G)


def acceleration_box(state,T,p,d,A=None,known=None,unknown=(0.,0.),tight=False):
    """Contains every acceleration at elapsed times in [0,T]."""
    s=np.asarray(state,float);V=p.speed_max;A=global_longitudinal_bound(p,d,unknown) if A is None else A
    x=I(s[0]-V*T,s[0]+V*T);y=I(s[1]-V*T,s[1]+V*T)
    q=I(float(effort_flow(s[5],-1,T,p)),float(effort_flow(s[5],1,T,p)))
    g,H=terrain_intervals(x,y,d,known,unknown)
    if tight:
        G=math.hypot(g[0].maxabs(),g[1].maxabs())
        traction=max(p.brake*max(0.,-q.lo),p.force*max(0.,q.hi))/p.mass
        A=min(A,traction+p.rolling*9.81+p.drag*V**2/p.mass+9.81*G/math.sqrt(1+G*G))
    v=I(max(0,s[3]-A*T),min(V,s[3]+A*T))
    # At least one front-wheel/equivalent-steering Jacobian is >=1 on this
    # declared steering domain. Thus |delta_dot| <= wheel_rate.
    if p.track/(2*p.wheelbase)*math.tan(p.steer_max)>2:raise ValueError('Steering-domain lemma not applicable')
    delta=I(max(-p.steer_max,s[4]-p.wheel_rate*T),min(p.steer_max,s[4]+p.wheel_rate*T))
    k=I(math.tan(delta.lo)/p.wheelbase,math.tan(delta.hi)/p.wheelbase)
    # This first reachable yaw bound is valid before any interval tightening.
    yaw=I(s[2]-v.hi*k.maxabs()*T,s[2]+v.hi*k.maxabs()*T)
    if tight:
        # Right-endpoint sum of a monotone upper bound on |yaw_dot|.
        turn=0.
        for part in range(1,9):
            tau=T*part/8;upper_v=min(V,max(0.,s[3])+A*tau)
            upper_delta=min(p.steer_max,abs(s[4])+p.wheel_rate*tau)
            turn+=upper_v*math.tan(upper_delta)/p.wheelbase*T/8
        yaw=I(s[2]-turn,s[2]+turn)
    h=[yaw.cos(),yaw.sin()];left=[-h[1],h[0]]
    slope=g[0]*h[0]+g[1]*h[1];den=1+slope.square();root=den.sqrt()
    envelope=I(min(p.force,p.power/max(v.hi,1e-6)),min(p.force,p.power/max(v.lo,1e-6)))
    # Force increases monotonically with q. Splitting sign avoids multiplying
    # independent drive/brake intervals and counting impossible combinations.
    traction=I(min(q.lo*p.brake,q.lo*envelope.lo,q.lo*envelope.hi),
               max(q.hi*p.brake,q.hi*envelope.lo,q.hi*envelope.hi))
    # Brake scaling only applies when q<0; drive scaling only when q>=0.
    traction=I(q.lo*p.brake if q.lo<0 else q.lo*envelope.lo,
               q.hi*p.brake if q.hi<0 else q.hi*envelope.hi)
    acc=traction/p.mass-p.rolling*9.81*(v/.05).tanh()/root-p.drag*v.square()/p.mass-9.81*slope/root
    if v.lo==0:acc=acc.hull(0.)  # arbitrary braking -> stationary parking
    bend=h[0]*(H[0][0]*h[0]+H[0][1]*h[1])+h[1]*(H[1][0]*h[0]+H[1][1]*h[1])
    bend+=k*(g[0]*left[0]+g[1]*left[1])
    longitudinal=acc/root-v.square()*slope/den.square()*bend
    lateral=v.square()/den*k
    return [longitudinal*h[i]+lateral*left[i] for i in range(2)]


def ca_remainder(packet,T,p,d,known=None,unknown=(0.,0.),partitions=4):
    """Integral of bounds on |a(s)-a(0)|, without differentiating acceleration."""
    if T<=0:return 0.
    state=np.asarray(packet['state']);a0=np.asarray(packet['ground_acceleration']);A=global_longitudinal_bound(p,d,unknown)
    r=0.
    for i in range(partitions):
        low=T*i/partitions;high=T*(i+1)/partitions
        a=acceleration_box(state,high,p,d,A,known,unknown)
        E=math.hypot((a[0]-a0[0]).maxabs(),(a[1]-a0[1]).maxabs())
        r+=E*(T*(high-low)-.5*(high*high-low*low))
    return float(r)


def local_ball(packet,t,H,p,d,feed,known=None,unknown=(0.,0.)):
    age=max(0.,t-packet['time']);a=np.asarray(packet['ground_acceleration']);v=np.asarray(packet['ground_velocity'])
    remainder=ca_remainder(packet,age+H,p,d,known,unknown)
    # One fixed center at current CA estimate in a frame translating by feed.
    drift=float(np.linalg.norm(v+age*a-feed))*H+.5*float(np.linalg.norm(a))*H*H
    return remainder+drift


def cached_local_ball(packet,t,H,p,road,feed):
    """Exact-value per-road/per-control-time memoization; no stale reuse."""
    epoch=(float(t),float(H),p)
    if getattr(road,'_enclosure_epoch',None)!=epoch:
        road._enclosure_epoch=epoch;road._enclosure_cache={}
    key=(float(packet['time']),tuple(packet['state']),tuple(packet['ground_velocity']),tuple(packet['ground_acceleration']),tuple(feed))
    if key not in road._enclosure_cache:
        road._enclosure_cache[key]=local_ball(packet,t,H,p,road.description,feed)
    return road._enclosure_cache[key]


def global_ground_bound(p,d):
    G=.12*math.hypot(1/14,1/9) if d['enabled'] else 0.
    K=.12*(1/14**2+1/9**2) if d['enabled'] else 0.
    if d['enabled']:
        parts=[(d['hill_height'],min(d['hill_sx'],d['hill_sy']))]
        parts += [(h['height'],.65*h['radius']) for h in d['hazards'] if h['kind']!='rock']
        for height,width in parts:G+=abs(height)/(math.sqrt(math.e)*width);K+=abs(height)/width**2
    V=p.speed_max;k=math.tan(p.steer_max)/p.wheelbase
    return global_longitudinal_bound(p,d)+3*math.sqrt(3)/16*V*V*(K+G*k)+V*V*k


def global_ball(packet,t,H,p,d,feed):
    age=max(0.,t-packet['time']);a=np.asarray(packet['ground_acceleration']);v=np.asarray(packet['ground_velocity'])
    # Valid CV remainder expressed around the common CA center.
    return .5*np.linalg.norm(a)*age**2+.5*global_ground_bound(p,d)*(age+H)**2+np.linalg.norm(v-feed)*H
