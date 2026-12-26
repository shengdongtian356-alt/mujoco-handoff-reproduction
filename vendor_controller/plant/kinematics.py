"""Ground position derivatives from the height-field vehicle state."""
import numpy as np
from .physics import quantities

def ground_motion(states,p,road):
    states=np.atleast_2d(states)
    rhs,q=quantities(states,np.zeros((len(states),2)),p,road)
    h=np.c_[np.cos(states[:,2]),np.sin(states[:,2])];left=np.c_[-h[:,1],h[:,0]]
    gradient=road.gradient(states[:,0],states[:,1]);H=road.hessian(states[:,0],states[:,1])
    velocity=rhs[:,:2];yaw_rate=rhs[:,2];slope=np.einsum('nd,nd->n',gradient,h)
    slope_rate=np.einsum('nd,ndk,nk->n',h,H,velocity)+np.einsum('nd,nd->n',gradient,left)*yaw_rate
    theta=q['grade'];theta_rate=slope_rate/(1+slope*slope)
    acceleration=(rhs[:,3]*np.cos(theta)-states[:,3]*np.sin(theta)*theta_rate)[:,None]*h
    acceleration+=states[:,3,None]*np.cos(theta)[:,None]*yaw_rate[:,None]*left
    return velocity,acceleration,rhs[:,3],yaw_rate
