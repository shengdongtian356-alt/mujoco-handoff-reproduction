"""A public, common fleet-progress contract; physical vehicles still integrate.

The three-segment cubic speed profile has an analytic position integral.
Only the six assigned service members and the recruited member adopt it.
Other vehicles keep their own causal obstacle-avoidance routes.
"""
import numpy as np


def progress(sc, t, profile=None):
    v = float(sc['speed'])
    if profile is None:
        profile = sc.get('progress_profile')
    if profile is None:
        return np.array([45. + v*t, 0.]), np.array([v, 0.])
    start, duration, scale = profile['start'], profile['duration'], profile['scale']
    ramp = min(2., duration/2)
    u = np.clip(t-start, 0., duration)
    first = np.minimum(u, ramp)
    integral = ramp*((first/ramp)**3 - .5*(first/ramp)**4)
    integral += np.clip(u-ramp, 0., duration-2*ramp)
    tail = np.clip(u-(duration-ramp), 0., ramp)/ramp
    integral += ramp*(tail-tail**3+.5*tail**4)
    if u < ramp:
        z = u/ramp
        shape = 3*z*z-2*z*z*z
    elif u > duration-ramp:
        z = (u-duration+ramp)/ramp
        shape = 1-3*z*z+2*z*z*z
    else:
        shape = 1.
    if t < start or t >= start+duration:
        shape = 0.
    return np.array([45.+v*(t-(1-scale)*integral), 0.]), np.array([v*(1-(1-scale)*shape), 0.])


def batch_progress(sc, t, paths):
    profiles=[q.get('progress_profile') or dict(start=0.,duration=20.,scale=1.) for q in paths]
    start=np.array([p['start'] for p in profiles]);duration=np.array([p['duration'] for p in profiles]);scale=np.array([p['scale'] for p in profiles])
    ramp=np.minimum(2.,duration/2);u=np.clip(t-start,0.,duration)
    first=np.minimum(u,ramp)/ramp
    integral=ramp*(first**3-.5*first**4)+np.clip(u-ramp,0.,duration-2*ramp)
    tail=np.clip(u-duration+ramp,0.,ramp)/ramp
    integral+=ramp*(tail-tail**3+.5*tail**4)
    z=u/ramp;shape=np.where(u<ramp,3*z*z-2*z*z*z,np.where(u>duration-ramp,1-3*tail**2+2*tail**3,1.))
    shape=np.where((t<start)|(t>=start+duration),0.,shape)
    v=float(sc['speed'])
    return np.c_[45.+v*(t-(1-scale)*integral),np.zeros(len(paths))],np.c_[v*(1-(1-scale)*shape),np.zeros(len(paths))]
