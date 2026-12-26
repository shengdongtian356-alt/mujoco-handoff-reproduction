"""New, predeclared worlds. Scale changes actual traffic and candidate pool."""
from core import scenario
import numpy as np

FAMILIES=['nominal','heavy','obstacle','network','deadline','maneuver']
def task(seed,family,n=12):
    sc=scenario(seed,family);sc['planning_budget']=8.;sc['nominal_deadline_margin']=1.5
    sc['ground_jerk_bound']=12.;sc['ground_acceleration_bound']=5.
    sc['omrs_config']={'k1':.35,'k2':.3,'k3':2.5,'lookahead':2.,'handover':4.}
    if family in ['deadline','maneuver']:
        sc['release_deadline']=float(np.random.default_rng(seed+25001).uniform(22.,26.))
    if n>12:
        rng=np.random.default_rng(seed+32012);s=np.asarray(sc['initial']);extra=np.zeros((n-12,6))
        # Shoulder lanes have explicit separation; extra cars are actual
        # independently driven agents, not drawing-only scenery.
        lanes=[12.,-12.,18.,-18.,24.,-24.]
        for i,row in enumerate(extra):
            row[:2]=[10.-10.*(i//6),lanes[i%6]];row[:2]+=rng.uniform(-.2,.2,2)
            row[2]=rng.uniform(-.04,.04);row[3]=sc['speed']+rng.uniform(-.04,.04)
            row[5]=(sc['vehicle']['rolling']*sc['vehicle']['mass']*9.81+sc['vehicle']['drag']*row[3]**2)/sc['vehicle']['force']
        sc['initial']=np.vstack((s,extra)).tolist();sc['free_targets']+=extra[:,1].tolist()
        sc['free_phases']+=rng.uniform(0,2*np.pi,len(extra)).tolist()
        sc['candidate_ids']+=list(range(12,min(n,18)))
        # Eight seconds remains the same budget as the twelve-car protocol.
        # Larger searches may overrun; those outcomes are retained as failures.
    sc['fleet_size']=n
    return sc
