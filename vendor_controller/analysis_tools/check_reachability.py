"""Independent simulated adversarial-input check; not a validated ODE theorem."""
import sys,json
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core import ROOT,Vehicle,Road,save
from plant.sensors import ground_motion
from plant.physics import step
from reachable_enclosure import prefix_box,local_halfwidth
from physical_box import local_halfwidth as old_half

def main():
    rng=np.random.default_rng(67091);rows=[];total=0;ratios=[];max_excess=-1e9
    for mass in [1200.,2100.]:
        for enabled in [False,True]:
            p=Vehicle(mass=mass,power=2200. if mass>1500 else 3000.)
            road=Road(dict(enabled=enabled,hill_height=1.4,hill_x=64.,hill_y=0.,hill_sx=22.,hill_sy=22.,hazards=[dict(id=0,kind='pothole',x=31.,y=15.,radius=1.2,height=-.35)]))
            initial=np.zeros((96,6));initial[:,0]=rng.uniform(25,85,96);initial[:,1]=rng.uniform(-20,20,96);initial[:,2]=rng.uniform(-.7,.7,96)
            initial[:,3]=rng.choice([0.,.05,.9,1.4],96);initial[:,4]=rng.uniform(-.2,.2,96);initial[:,5]=rng.uniform(-.5,.7,96)
            vel,acc,*_=ground_motion(initial,p,road);packets=[dict(time=0.,state=s,ground_velocity=v,ground_acceleration=a) for s,v,a in zip(initial,vel,acc)]
            bounds={};widths={};feed=np.array([.9,0.]);H=.1
            for T in [.3,.65,.9]:
                bounds[T]=[prefix_box(s,T,p,road.description)[0] for s in initial]
                widths[T]=np.array([local_halfwidth(q,T-H,H,p,road,feed) for q in packets]);legacy=np.array([old_half(q,T-H,H,p,road,feed) for q in packets]);ratios.extend((np.minimum(widths[T],legacy)/legacy).ravel().tolist());widths[T]=np.minimum(widths[T],legacy)
            state=initial.copy();nsteps=450;dt=.002;bad=0;speed_outside=0
            for tick in range(nsteps+1):
                t=tick*dt
                for T in [.3,.65,.9]:
                    if t>T+1e-10:continue
                    b=bounds[T];truth=state[:,[0,1,3,2]];lo=np.array([[z.lo for z in row] for row in b]);hi=np.array([[z.hi for z in row] for row in b]);excess=float(np.max(np.maximum(lo-truth,truth-hi)));bad+=int(excess>1e-8);max_excess=max(max_excess,excess)
                    if t>=T-H-1e-10:
                        age=T-H;center=initial[:,:2]+age*vel+.5*age**2*acc;moving=state[:,:2]-(t-age)*feed;excess=float(np.max(abs(moving-center)-widths[T]));bad+=int(excess>1e-8);max_excess=max(max_excess,excess);total+=len(state)
                speed_outside+=int(np.any((state[:,3]<-1e-8)|(state[:,3]>p.speed_max+1e-8)))
                if tick==nsteps:break
                u=np.zeros((96,2));types=np.arange(96)%4
                u[:,0]=np.where(types==0,1.,np.where(types==1,-1.,np.where(types==2,(-1.)**(tick//10),rng.uniform(-1,1,96))))
                u[:,1]=np.where(types<2,p.steer_max*(-1.)**(np.arange(96)%2),p.steer_max*(-1.)**(tick//7+np.arange(96)))
                state=step(state,u,dt,p,road)
            rows.append(dict(mass=mass,terrain=enabled,trajectories=96,breaches=bad,outside_speed_domain=speed_outside));assert not bad and not speed_outside,rows[-1]
    out=dict(complete=True,trajectories=384,ca_hold_samples=total,max_excess=max_excess,median_width_ratio=float(np.median(ratios)),rows=rows,scope='2ms simulation samples under saturated/oscillating/random future controls. Initial packet only used by enclosure. Numerical evidence, not continuous-time or validated interval-ODE safety. No hardware calibration.')
    save(ROOT/'reachability_audit.json',out);print(out,flush=True)

if __name__=='__main__':main()
