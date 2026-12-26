"""Replay recorded plant into the SAME causal Network; development only."""
import json
import numpy as np
from core import ROOT,save,Vehicle,Settings,Road,reference,road_detect
from plant.sensors import Network
from physical_box import local_halfwidth
from algorithm import observed_state
from taylor_certificate import verify as taylor
from matrix_cube import verify as sdp
from coupled_certificate import bound_check

def main():
    rows=[]
    for seed in [41102,41103,41105]:
        folder=ROOT/'development_41101'/str(seed)/'root';sc=json.loads((folder/'scenario.json').read_text('utf8'));plan=json.loads((folder/'plan.json').read_text('utf8'))['plan']
        trace=np.load(folder/'physics_trace.npz');p=Vehicle(**sc['vehicle']);cfg=Settings(**sc['settings']);road=Road(sc['terrain']);network=Network(cfg,p,road,seed,sc['loss'],n=12)
        for tick,(t,state) in enumerate(zip(trace['time'],trace['state'])):
            if tick%round(cfg.sensing_dt/cfg.dt)==0:
                found,_,_=road_detect(state,p,cfg,road);network.update(float(t),state,found)
            if t not in [10.,14.,18.,22.]:continue
            beliefs=network.belief(2,float(t),state[2]);s,ids=observed_state(beliefs,float(t));mask=network.leases(2,t,beliefs,cfg.control_dt);feed=reference(sc,t)[1]
            half=np.zeros((12,2));nodes=sorted({0,1,2,3,4,5,plan['candidate']})
            for j in nodes:
                if j in beliefs:half[j]=local_halfwidth(beliefs[j],t,cfg.control_dt,p,road,feed)
            r=np.nextafter(np.linalg.norm(half,axis=1),np.inf)
            case=dict(x=s[:,:2].tolist(),radii=r.tolist(),halfwidths=half.tolist(),plan=dict(plan,edge_mask=mask.astype(int).tolist()),ends=[0.,.025],floor=sc['support_floor']+.002)
            root=bound_check(s[:,:2],r,case['plan'],case['ends'],case['floor'],optimized=True)[0];a=taylor(case);b=sdp(case)
            rows.append(dict(seed=seed,time=t,case=case,root=bool(root),taylor=a,sdp=b))
            print(seed,t,root,a['status'],round(a['wall_s'],3),b['status'],round(b['wall_s'],3),half[4].round(3),flush=True)
    save(ROOT/'causal_box_development.json',rows)

if __name__=='__main__':main()
