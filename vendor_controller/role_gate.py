import time
import numpy as np
import algorithm
from core import reference,save
from exact_audit import ff
from reachable_enclosure import cached_halfwidth
from role_portfolio import RolePortfolio

class RoleGate:
    def __init__(self,folder,kind):self.folder=folder;self.kind=kind;self.logs=[];self.engine=RolePortfolio(kind)
    def __call__(self,sc,t,alpha,plan,belief,fresh,p,road,known):
        if t>sc['release_deadline']+1e-8:return 0.,dict(reason='deadline_expired_no_advance')
        start=time.perf_counter();ref,feed=reference(sc,t);s,ids=algorithm.observed_state(belief,t);nodes=sorted({0,1,2,3,4,5,plan['candidate']})
        if any(j not in ids for j in plan['anchors']):return 0.,dict(reason='missing_anchor_state')
        half=np.zeros((len(fresh),2))
        for j in nodes:
            if j in belief:half[j]=cached_halfwidth(belief[j],t,sc['settings']['control_dt'],p,road,feed)
        radii=np.linalg.norm(half,axis=1)
        for j in nodes:
            while ff(radii[j])**2<sum(ff(z)**2 for z in half[j]):radii[j]=np.nextafter(radii[j],np.inf)
        k=plan['candidate'];error=np.linalg.norm(s[k,:2]-ref-plan['slot'])
        ready=bool(error<=sc['position_tolerance'] and np.linalg.norm(s[k,3]*np.array([np.cos(s[k,2]),np.sin(s[k,2])])-feed)<=sc['velocity_tolerance'])
        dt=sc['settings']['control_dt'];target=min(1.,alpha+dt*sc['transfer_max_rate'],1. if ready else .95)
        if target<=alpha+1e-9:return 0.,dict(reason='progress_cap',readiness=ready)
        case=dict(x=s[:,:2].tolist(),radii=radii.tolist(),halfwidths=half.tolist(),plan=dict(plan,edge_mask=np.asarray(fresh,int).tolist()),ends=[alpha,target],floor=sc['support_floor']+.002)
        budget=min(dt,float(sc.get('certificate_budget_s',dt)));q=self.engine.verify(case,start,budget);wall=time.perf_counter()-start;allowed=bool(q['certified'] and wall<=budget);index=len(self.logs)
        log=dict(time=t,alpha=alpha,target=target,status=q['status'],certified=allowed,search_certified=q['certified'],wall_s=wall,overrun=wall>budget,budget_s=budget,
                 candidate=k,halfwidths=half.tolist(),radii=radii.tolist(),certificate_nodes=nodes,centers=s[nodes,:2].tolist(),leased_edges=np.argwhere(np.triu(fresh,1)).tolist(),readiness=ready,recovered_root=q.get('max_dims') is not None,
                 proof_graph=q.get('proof_graph'),role_trace=q.get('role_trace'),case=case,packets={str(j):{key:np.asarray(value).tolist() for key,value in belief[j].items()} for j in nodes if j in belief},interval=dict(feasible=allowed,lower=alpha,upper=target if allowed else alpha))
        if allowed:
            path=f'proofs/{index:05d}.json';save(self.folder/path,dict(case=case,result=q));log['box_proof']=path
        self.logs.append(log);return (target-alpha)/dt if allowed else 0.,{k:v for k,v in log.items() if k not in ['time','alpha']}
