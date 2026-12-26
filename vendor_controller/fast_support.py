"""Vectorized exact elimination of two uncoupled optional branch nodes."""
import numpy as np
from core import BASE


def support_batch(states,plans,alpha):
    x=np.asarray(states)[...,:2];m=len(plans);bi=np.arange(m)
    alpha=np.broadcast_to(alpha,(m,))
    S=np.zeros((m,6,6))
    def projection(a,b):
        d=b-a;g=d/np.maximum(np.linalg.norm(d,axis=-1,keepdims=True),1e-12)
        return np.eye(2)-g[...,None]*g[...,None,:]
    for i,j in BASE:
        P=projection(x[:,i],x[:,j])
        if i>=2:S[:,2*(i-2):2*(i-2)+2,2*(i-2):2*(i-2)+2]+=P
        if j>=2:S[:,2*(j-2):2*(j-2)+2,2*(j-2):2*(j-2)+2]+=P
        if i>=2 and j>=2:
            a=slice(2*(i-2),2*(i-2)+2);b=slice(2*(j-2),2*(j-2)+2)
            S[:,a,b]-=P;S[:,b,a]-=P
    candidate=np.array([q['candidate'] for q in plans])
    for nodes,weight,is_new in [(np.full(m,5),1-alpha,False),(candidate,alpha,True)]:
        A=np.zeros((m,2,2));C=np.zeros((m,6,2))
        for j in range(5):
            present=np.array([j in q['anchors'] for q in plans]) if is_new else np.full(m,j in [2,3,4])
            P=projection(x[bi,nodes],x[:,j])*np.where(present,weight,0.)[:,None,None]
            A+=P
            if j>=2:
                a=slice(2*(j-2),2*(j-2)+2);S[:,a,a]+=P;C[:,a,:]-=P
        S-=C@np.linalg.pinv(A,rcond=1e-10)@np.swapaxes(C,1,2)
    S=(S+np.swapaxes(S,1,2))/2
    return np.maximum(0.,np.linalg.eigvalsh(S)[:,0])
