"""Causal realization-aware reference for the incoming bearing branch."""
import numpy as np

def virtual_offset(position,reference,slot,rule='realized',planned=None):
    """Follow observed vehicle pose far away, recover target bearing near slot.

    alpha sets edge strength, whereas beta sets incoming target geometry.
    This separates transfer progress from an infeasible intermediate formation
    displacement. The candidate still follows its executable approach curve.
    """
    if rule=='planned':return np.asarray(planned),0.
    if rule!='realized':raise ValueError(rule)
    position=np.asarray(position,float);reference=np.asarray(reference,float);slot=np.asarray(slot,float)
    error=np.linalg.norm(position-reference-slot,axis=-1)
    z=np.clip((2.-error)/1.5,0,1)
    beta=z*z*z*(10.-15.*z+6.*z*z)
    return (1-beta[...,None])*(position-reference)+beta[...,None]*slot,beta

def packet_ball(packet,t,horizon,acceleration_bound=5.,position_error=0.,velocity_error=0.,jerk_bound=12.):
    """CV enclosure conditional on a bound on TRUE ground acceleration.

    Exact publisher ground velocity is in the current simulation. For hardware
    the measured position/velocity error bounds must be supplied independently.
    A future-time ball is centered at the corresponding CV extrapolated point.
    """
    age=max(0.,t-packet['time'])+horizon
    remainder=jerk_bound*age**3/6 if 'ground_acceleration' in packet else .5*acceleration_bound*age*age
    return position_error+velocity_error*age+remainder
