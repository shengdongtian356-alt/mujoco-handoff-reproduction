"""SRG recursion, with an explicitly finite, nominal Ackermann rollout adapter.

Source: Garone, Di Cairano & Kolmanovsky survey, Section 2.2, Eq.(9),
and the following diagonal vector-reference-governor generalization.
The source's infinite admissible set is NOT available for this plant. Thus
this is a method-level adapter, not reproduction of its invariance theorem.
Only received states, announced approach and surveyed/currently known map
are used. No future packet losses, unknown rocks or traffic intents are read.
"""
import time
import numpy as np
from core import (OFFSETS, reference, graph, trajectory_velocity_batch,
                  path_velocity, commands, step, Road)

class ScalarGovernor:
    def __init__(self, horizon=6., error_limit=.30, dt=.25, vector=False, reanchor=False):
        self.horizon=horizon;self.error_limit=error_limit;self.dt=dt
        self.q=None;self.logs=[];self.key=None
        self.vector=vector
        self.reanchor=reanchor
        scalar=np.array([1.,.75,.5,.25,.125,.0625,0.])
        self.grid=(np.array([(a,b) for a in [1.,.5,.125,0.] for b in [1.,.5,.125,0.]])
                   if vector else scalar[:,None])

    def update(self, sc,t,plan,estimates,weights,p,road,known,alpha=None,fresh=None):
        start=time.perf_counter();k=plan['candidate'];ref,feed=reference(sc,t)
        key=(k,plan['path']['t0'])
        if self.key!=key:
            self.q=np.asarray(estimates[k][:2])-ref;self.key=key
        if self.reanchor:self.q=np.asarray(estimates[k][:2])-ref
        proposed=self.q[None]+self.grid*(np.asarray(plan['slot'])-self.q)[None]
        n=len(weights);initial=np.zeros((n,6));initial[:,:2]=-10000.
        for j,s in estimates.items():initial[j]=s
        s=np.repeat(initial[None],len(proposed),axis=0)
        desc=dict(road.description)
        desc['hazards']=[h for h in road.hazards if h['kind']!='rock' or h['id'] in known]
        nominal=Road(desc);M=len(proposed);peak=np.zeros(M);maxeffort=np.zeros(M)
        offsets=np.repeat(graph(plan,1.)[1][None],M,axis=0);offsets[:,k]=proposed
        delta=offsets[:,None]-offsets[:,:,None]
        g=delta/np.maximum(np.linalg.norm(delta,axis=-1,keepdims=True),1e-9)
        project=np.eye(2)-g[...,None]*g[...,None,:]
        if alpha is None:alpha=float(weights[k].max())
        if fresh is None:raise ValueError('Forecast requires delivered edge mask, including prospective edges at alpha=0')
        coeff=np.repeat(np.asarray(plan['path']['coeff'])[None],M,axis=0)
        pt0=np.full(M,plan['path']['t0']);T=np.full(M,plan['path']['T'])
        detour=np.full(M,plan['path'].get('detour',0.))
        for h in range(round(self.horizon/self.dt)+1):
            now=t+h*self.dt;rr,vv=reference(sc,now)
            peak=np.maximum(peak,np.linalg.norm(s[:,[2,3,4],:2]-rr-OFFSETS[[2,3,4]],axis=-1).max(axis=1))
            if h==round(self.horizon/self.dt):break
            # Hold proposed reference but forecast the announced topology
            # ramp. Freezing alpha at0 would incorrectly admit a terminal
            # reference before its branch exerts any control force.
            future_alpha=min(.95,alpha+sc['transfer_max_rate']*(h+1)*self.dt)
            future_weights=graph(plan,future_alpha)[0]*fresh
            degrees=np.maximum(future_weights.sum(axis=1),1e-9)
            relative=s[:,:,None,:2]-s[:,None,:,:2]
            corr=np.einsum('ij,bijdk,bijk->bid',future_weights,project,relative)
            desired=s[...,3,None]*np.stack((np.cos(s[...,2]),np.sin(s[...,2])),axis=-1)
            formation=vv-sc['formation_gain']*corr/degrees[None,:,None]
            desired[:,2:6]=formation[:,2:6]
            for i in [0,1]:desired[:,i]=path_velocity(s[:,i],rr+OFFSETS[i],vv)
            desired[:,k]=trajectory_velocity_batch(s[:,k],coeff,pt0,T,detour,now,p)
            desired*=np.minimum(1.,2.6/np.maximum(np.linalg.norm(desired,axis=-1,keepdims=True),1e-9))
            u=commands(s.reshape(-1,6),desired.reshape(-1,2),p,nominal).reshape(M,n,2)
            maxeffort=np.maximum(maxeffort,abs(u[:,[2,3,4],0]).max(axis=1))
            # Same actuator physical clipping; raw incumbent effort is also checked.
            s=step(s.reshape(-1,6),u.reshape(-1,2),self.dt,p,nominal).reshape(M,n,6)
        feasible=(peak<=self.error_limit+1e-12)&(maxeffort<=1.+1e-12)
        eligible=np.flatnonzero(feasible)
        index=(int(eligible[np.argmin(np.linalg.norm(proposed[eligible]-plan['slot'],axis=1))])
               if len(eligible) else len(proposed)-1)
        self.q=proposed[index].copy()
        self.logs.append(dict(time=t,kappa=self.grid[index].copy(),
            q=self.q.copy(),predicted_peak=float(peak[index]),max_raw_incumbent_effort=float(maxeffort[index]),
            feasible=bool(len(eligible)),tested_peaks=peak.copy(),tested_feasible=feasible.copy(),cpu_s=time.perf_counter()-start))
        return self.q.copy()
