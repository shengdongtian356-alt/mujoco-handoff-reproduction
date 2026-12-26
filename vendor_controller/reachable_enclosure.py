"""Monotone refinement of prefix reachable states under ALL admissible inputs.

Every update is an intersection of independently valid outer enclosures.
No observed future command, future state or trajectory-fitting parameter.
Real-arithmetic inclusion lemma is separate from finite precision/ODE audit.
"""
import math
import numpy as np
from local_enclosure import I,terrain_intervals,global_longitudinal_bound
from plant.physics import effort_flow

def intersection(a,b):
    lo=max(a.lo,b.lo);hi=min(a.hi,b.hi)
    if lo>hi:raise ValueError('Empty reachable-state intersection')
    return I(lo,hi)

def primitive(state,T,p,d,tube):
    x,y,v,yaw=tube
    q=I(float(effort_flow(state[5],-1,T,p)),float(effort_flow(state[5],1,T,p)))
    delta=I(max(-p.steer_max,state[4]-p.wheel_rate*T),min(p.steer_max,state[4]+p.wheel_rate*T))
    k=I(math.tan(delta.lo)/p.wheelbase,math.tan(delta.hi)/p.wheelbase)
    g,H=terrain_intervals(x,y,d)
    h=[yaw.cos(),yaw.sin()];left=[-h[1],h[0]]
    slope=g[0]*h[0]+g[1]*h[1];den=1+slope.square();root=den.sqrt()
    envelope=I(min(p.force,p.power/max(v.hi,1e-6)),min(p.force,p.power/max(v.lo,1e-6)))
    traction=I(q.lo*p.brake if q.lo<0 else q.lo*envelope.lo,q.hi*p.brake if q.hi<0 else q.hi*envelope.hi)
    acc=traction/p.mass-p.rolling*9.81*(v/.05).tanh()/root-p.drag*v.square()/p.mass-9.81*slope/root
    if v.lo==0:acc=acc.hull(0.)
    velocity=[v/root*z for z in h];turn=v/root*k
    bend=h[0]*(H[0][0]*h[0]+H[0][1]*h[1])+h[1]*(H[1][0]*h[0]+H[1][1]*h[1])
    bend+=k*(g[0]*left[0]+g[1]*left[1])
    longitudinal=acc/root-v.square()*slope/den.square()*bend
    lateral=v.square()/den*k
    ground_acc=[longitudinal*h[j]+lateral*left[j] for j in range(2)]
    return acc,velocity,turn,ground_acc

def prefix_box(state,T,p,d,iterations=3):
    s=np.asarray(state,float);V=p.speed_max;A=global_longitudinal_bound(p,d)
    if p.track/(2*p.wheelbase)*math.tan(p.steer_max)>2:raise ValueError('Steering lemma domain')
    v=I(max(0,s[3]-A*T),min(V,s[3]+A*T))
    delta=min(p.steer_max,abs(s[4])+p.wheel_rate*T)
    yaw=I(s[2]-v.hi*math.tan(delta)/p.wheelbase*T,s[2]+v.hi*math.tan(delta)/p.wheelbase*T)
    tube=[I(s[0]-V*T,s[0]+V*T),I(s[1]-V*T,s[1]+V*T),v,yaw]
    for _ in range(iterations):
        acc,velocity,turn,_=primitive(s,T,p,d,tube)
        dx=[I(min(0,z.lo),max(0,z.hi))*T for z in velocity]
        dv=I(min(0,acc.lo),max(0,acc.hi))*T
        dq=I(min(0,turn.lo),max(0,turn.hi))*T
        tube=[intersection(tube[0],s[0]+dx[0]),intersection(tube[1],s[1]+dx[1]),
              intersection(tube[2],I(max(0,s[3]+dv.lo),min(V,s[3]+dv.hi))),intersection(tube[3],s[2]+dq)]
    return tube,primitive(s,T,p,d,tube)[3]

def local_halfwidth(packet,t,H,p,road,feed,partitions=4):
    age=max(0.,t-packet['time']);T=age+H;s=np.asarray(packet['state']);a0=np.asarray(packet['ground_acceleration']);v0=np.asarray(packet['ground_velocity'])
    rem=np.zeros(2)
    for i in range(partitions):
        lo=T*i/partitions;hi=T*(i+1)/partitions
        _,acc=prefix_box(s,hi,p,road.description)
        rem+=np.array([(z-a0[j]).maxabs() for j,z in enumerate(acc)])*(T*(hi-lo)-.5*(hi*hi-lo*lo))
    width=rem+abs(v0+age*a0-np.asarray(feed))*H+.5*abs(a0)*H*H
    return np.nextafter(width+1e-9*(1+width),np.inf)

def cached_halfwidth(packet,t,H,p,road,feed):
    epoch=(float(t),float(H),p)
    if getattr(road,'_reachable_epoch',None)!=epoch:road._reachable_epoch=epoch;road._reachable_cache={}
    key=(float(packet['time']),tuple(packet['state']),tuple(packet['ground_velocity']),tuple(packet['ground_acceleration']),tuple(feed))
    if key not in road._reachable_cache:
        from physical_box import cached_halfwidth as legacy
        # Both valid enclosures use EXACTLY the same fixed CA center.
        road._reachable_cache[key]=np.minimum(local_halfwidth(packet,t,H,p,road,feed),legacy(packet,t,H,p,road,feed))
    return road._reachable_cache[key].copy()
