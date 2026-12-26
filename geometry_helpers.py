"""Rotation conversion (MuJoCo w,x,y,z) and role colors, copied from bridge."""
import numpy as np
def quaternion(R):
    K=np.array([[R[0,0]-R[1,1]-R[2,2],R[0,1]+R[1,0],R[0,2]+R[2,0],R[2,1]-R[1,2]],
        [R[0,1]+R[1,0],R[1,1]-R[0,0]-R[2,2],R[1,2]+R[2,1],R[0,2]-R[2,0]],
        [R[0,2]+R[2,0],R[1,2]+R[2,1],R[2,2]-R[0,0]-R[1,1],R[1,0]-R[0,1]],
        [R[2,1]-R[1,2],R[0,2]-R[2,0],R[1,0]-R[0,1],np.trace(R)]])/3
    _,v=np.linalg.eigh(K);q=v[:,-1][[3,0,1,2]];return q if q[0]>=0 else -q
def color(i,k):
    return [.78,.37,.64,1] if i==5 else ([.95,.66,.16,1] if i==k else ([.12,.48,.56,1] if i<6 else ([.35,.48,.68,1] if i<10 else [.51,.55,.59,1])))
