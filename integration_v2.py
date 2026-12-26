"""Adapt the frozen controller to actual measured MuJoCo vehicle states."""
import copy,json,time
from dataclasses import replace
import numpy as np
from plant_native_v2 import ContactWorld,ROOT,SOURCE,mj
import experiment,algorithm,role_gate
import plant.sensors as sensors
from plant.terrain import Road
from plant.physics import quantities as nominal_quantities,commands as nominal_commands
from core import save,reference
from role_gate import RoleGate

class NativeGate(RoleGate):
    def __call__(self,sc,t,alpha,plan,belief,fresh,p,road,known):
        # CV centers must be paired with the CV envelope. No old RK envelope
        # is applied to the new contact dynamics. This is conditional on A.
        original=role_gate.cached_halfwidth
        def enclosure(packet,now,H,p_,road_,feed):
            age=max(0.,now-packet['time']);v=np.asarray(packet['ground_velocity'])
            width=.5*sc['contact_acceleration_bound']*(age+H)**2+abs(v-feed)*H
            return np.nextafter(np.full(2,width) if np.ndim(width)==0 else width+1e-9,np.inf)
        role_gate.cached_halfwidth=enclosure
        try:return super().__call__(sc,t,alpha,plan,belief,fresh,p,road,known)
        finally:role_gate.cached_halfwidth=original

def native_detection(w,s,p,cfg,road):
    cams=np.array([w.model.camera(f'onboard_{i}').id for i in range(w.n)])
    pos=w.data.cam_xpos[cams].copy();axes=-w.data.cam_xmat[cams].reshape(-1,3,3)[:,:,2]
    found=[set() for _ in range(w.n)]
    for i in range(w.n):
        for h in road.hazards:
            target=np.array([h['x'],h['y'],float(road.height(h['x'],h['y']))+(h['height']*.8 if h['kind']=='rock' else .005)])
            delta=target-pos[i];distance=np.linalg.norm(delta)
            if distance<.3 or distance>cfg.camera_range or delta@axes[i]/distance<np.cos(cfg.camera_halfangle):continue
            hit=np.array([-1],np.int32);length=mj.mj_ray(w.model,w.data,pos[i],delta/distance,None,True,int(w.bodies[i]),hit)
            if length<0:continue
            point=pos[i]+length*delta/distance
            if h['kind']=='rock':ok=hit[0]==w.model.geom(f"hazard_{h['id']}").id
            else:ok=hit[0]==w.model.geom('terrain').id and np.linalg.norm(point[:2]-target[:2])<.25
            if ok:found[i].add(h['id'])
    return found,pos,axes

def run_one(sc,folder,method,proposal=None):
    folder=ROOT/folder;folder.mkdir(parents=True,exist_ok=True);w=ContactWorld(sc)
    sc=copy.deepcopy(sc);sc['initial']=w.initial_state.tolist();sc['plant']='MuJoCo free bodies, suspensions, four driven wheels and front steering';sc['contact_acceleration_bound']=float(sc.get('contact_acceleration_bound',4.))
    sc['geometry_reference']='planned';sc['reference_adapter']='readiness_geometry';sc['enclosure']='CV + conditional contact acceleration bound'
    gate=NativeGate(folder,method.removeprefix('role_'));proposal_state={};original_motion=sensors.ground_motion;original_radio=sensors.radio_positions
    integral=np.zeros(w.n)
    def actual_commands(s,desired,p,road,known=None):
        allocation=replace(p,lateral_max=.55*p.lateral_max)
        desired=np.array(desired,copy=True)
        speed5=np.linalg.norm(desired[5]);desired[5]*=min(1.,1.2/max(speed5,1e-9))
        u=nominal_commands(s,desired,allocation,road,known)
        # Shared low-level PI speed tracking compensates contact-model mismatch;
        # it does not see candidate outcomes or change topology decisions.
        target=np.minimum(np.linalg.norm(desired,axis=1),p.speed_max)
        curve=np.maximum(abs(np.tan(s[:,4])),1e-6)/p.wheelbase
        target=np.minimum(target,np.sqrt(.82*allocation.lateral_max/curve));error=target-s[:,3]
        active=(abs(u[:,0])<.95)|((u[:,0]*error)<0)
        integral[:]=np.clip(integral+.1*.35*error*active,-.35,.35)
        u[:,0]+=integral
        return u
    def measured_motion(state,p,road):
        s=np.atleast_2d(state);actual=w.state();ids=[]
        for row in s:
            delta=np.max(abs(actual-row),axis=1);i=int(np.argmin(delta))
            if delta[i]>1e-6:return original_motion(state,p,road)
            ids.append(i)
        ids=np.array(ids);velocity=w.velocity()[ids];yawrate=[]
        for i in ids:
            spatial=np.zeros(6);mj.mj_objectVelocity(w.model,w.data,mj.mjtObj.mjOBJ_BODY,int(w.bodies[i]),spatial,0);yawrate.append(spatial[2])
        yawrate=np.asarray(yawrate)
        # Beacons explicitly use CV prediction. Measured acceleration is logged
        # for audit, not advertised as an exact constant-acceleration model.
        return velocity,np.zeros_like(velocity),np.zeros(len(ids)),yawrate
    def actual_quantities(s,u,p,road,known=None):
        rhs,q=nominal_quantities(s,u,p,road,known);m=w.measure()
        for name in ['power','wheel_angles','wheel_rates','lateral','grade']:q[name]=m[name]
        q['drive']=m['force'];q['friction']=np.hypot(m['force']/p.mass,m['lateral'])/(p.friction*9.81*np.maximum(.1,np.cos(m['grade'])))
        return rhs,q
    class ActualRoad(Road):
        def pose(self,state,p,known=None):
            out=super().pose(state,p,known);s=np.atleast_2d(state);actual=w.state()
            if s.shape==actual.shape and np.max(abs(s-actual))<1e-6:
                m=w.measure();out.update(z=m['height'],forward=m['body_rotation'][:,:,0],left=m['body_rotation'][:,:,1],up=m['body_rotation'][:,:,2],pitch=m['pitch'],roll=m['roll'])
            return out
    class ActualNetwork(sensors.Network):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            # Surveyed high-resolution elevation already contains pits/bumps.
            # Rocks still require native cone/ray observation and radio reports.
            surveyed={h['id'] for h in w.road.hazards if h['kind']!='rock'}
            for known in self.known:known.update(surveyed)
    def native_radio(s,road):
        actual=w.state();ids=[]
        for row in np.atleast_2d(s):
            distance=np.max(abs(actual-row),axis=1);i=int(np.argmin(distance))
            if distance[i]>1e-6:return original_radio(s,road)
            ids.append(i)
        return w.data.site_xpos[w.refs[ids]].copy()+np.array([0.,0.,1.])
    def choose(sc,t,belief,known,p,road,only=None):
        if proposal is not None:
            if t<proposal[1]['time']-1e-8:return None,dict(time=t,records=[],known=sorted(known),cpu=0.,chosen=None)
            if proposal_state.get('delivered'):return None,dict(time=t,records=[],known=sorted(known),cpu=0.,chosen=None)
            proposal_state['delivered']=True;plan,decision=copy.deepcopy(proposal);decision['time']=t;return plan,decision
        if 'plan' in proposal_state:return None,dict(time=t,records=[],known=sorted(known),cpu=0.,chosen=None)
        plan,decision=algorithm.choose_nominal(sc,t,belief,known,p,road,only=only)
        if plan is not None and 'plan' not in proposal_state:proposal_state['plan']=(copy.deepcopy(plan),copy.deepcopy(decision))
        return plan,decision
    changes={'step':lambda s,u,dt,p,road,known=None:w.advance(u,dt),'quantities':actual_quantities,'commands':actual_commands,'Network':ActualNetwork,'road_detect':lambda s,p,cfg,road:native_detection(w,s,p,cfg,road),'Road':ActualRoad,'choose':choose,'transfer_rate':gate}
    before={k:getattr(experiment,k) for k in changes}
    try:
        for k,v in changes.items():setattr(experiment,k,v)
        sensors.ground_motion=measured_motion
        sensors.radio_positions=native_radio
        result=experiment.run(sc,folder,mode='guarded')
    finally:
        for k,v in before.items():setattr(experiment,k,v)
        sensors.ground_motion=original_motion
        sensors.radio_positions=original_radio
        w.save(folder)
    save(folder/'gate_queries.json',gate.logs)
    result.update(mode=method,engine='MuJoCo',mujoco_version=mj.__version__,actual_dynamics_steps=w.steps,contact_acceleration_bound=sc['contact_acceleration_bound'],queries=len(gate.logs),budget_overruns=sum(x['overrun'] for x in gate.logs),accepted_queries=sum(x['certified'] for x in gate.logs),peak_ground_acceleration=w.micro_peak['acceleration'],microstep_peaks=w.micro_peak,native_contacts_min=int(min(x['contacts'] for x in w.telemetry)))
    limits=dict(power=w.p.power,wheel_angle=w.p.wheel_angle,wheel_rate=w.p.wheel_rate,speed=w.p.speed_max,lateral=w.p.lateral_max,unexpected_contacts=0.)
    result['native_microstep_violations']={k:bool(w.micro_peak[k]>v+1e-6) for k,v in limits.items()}
    result['conditional_acceleration_assumption_observed']=bool(w.micro_peak['acceleration']<=sc['contact_acceleration_bound']+1e-6)
    result['sampled_task_success']=result['success']
    result['success']=bool(result['success'] and not any(result['native_microstep_violations'].values()))
    if result['sampled_task_success'] and not result['success']:result['status']='native_microstep_failure'
    save(folder/'summary.json',result);return result,proposal_state.get('plan',proposal)

if __name__=='__main__':
    import argparse
    from task_factory import task
    parser=argparse.ArgumentParser();parser.add_argument('--seed',type=int,default=83002);parser.add_argument('--family',default='nominal');parser.add_argument('--method',default='role_minorant');a=parser.parse_args()
    sc=task(a.seed,a.family);sc['settings'].update(packet_delay=.2,packet_ttl=3.,radio_range=50.);sc.update(support_floor=.02,release_deadline=32.,certificate_budget_s=.1)
    result,_=run_one(sc,f'development_fine/{a.seed}/{a.method}',a.method);print(json.dumps(result,ensure_ascii=False,indent=2))
