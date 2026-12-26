"""Componentwise CA remainder for the same low-speed physical model."""
import math
import numpy as np
from local_enclosure import acceleration_box,global_longitudinal_bound

def local_halfwidth(packet,t,H,p,road,feed,partitions=4):
    age=max(0.,t-packet['time']);T=age+H;state=np.asarray(packet['state']);a0=np.asarray(packet['ground_acceleration']);v0=np.asarray(packet['ground_velocity'])
    global_acc=global_longitudinal_bound(p,road.description);remainder=np.zeros(2)
    for i in range(partitions):
        lo=T*i/partitions;hi=T*(i+1)/partitions
        acc=acceleration_box(state,hi,p,road.description,global_acc,tight=True)
        error=np.array([(acc[a]-a0[a]).maxabs() for a in range(2)])
        remainder+=error*(T*(hi-lo)-.5*(hi*hi-lo*lo))
    width=remainder+abs(v0+age*a0-np.asarray(feed))*H+.5*abs(a0)*H*H
    # Explicit numerical padding, rather than treating computed interval
    # endpoints as exact validated ODE bounds. Formal scope remains conditional.
    return np.nextafter(width+1e-10*(1+width),np.inf)

def cached_halfwidth(packet,t,H,p,road,feed):
    epoch=(float(t),float(H),p)
    if getattr(road,'_tight_box_epoch',None)!=epoch:
        road._tight_box_epoch=epoch;road._tight_box_cache={}
    key=(float(packet['time']),tuple(packet['state']),tuple(packet['ground_velocity']),tuple(packet['ground_acceleration']),tuple(feed))
    if key not in road._tight_box_cache:road._tight_box_cache[key]=local_halfwidth(packet,t,H,p,road,feed)
    return road._tight_box_cache[key].copy()
