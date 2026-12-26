"""Offline proof, task and native-state audits. Never reruns topology selection."""
import sys,json,copy,time,argparse
import numpy as np
from plant_native_v2 import ROOT,SOURCE,mj
sys.path.insert(0,str(SOURCE/'analysis_tools'))
from core import save,Vehicle,Settings,OFFSETS,reference
from audit_closed_loop import independent_support
from task_audit import check_task
from residual_recheck import recheck
from independent_box import geometry,matrix
from exact_audit import positive_definite,check
from plant.terrain import Road
from plant.physics import rectangle_gap

# Importing an upstream file also called audit would resolve this file. Load
# the old hold auditor explicitly by path, preserving its unchanged source.
import importlib.util
spec=importlib.util.spec_from_file_location('frozen_hold_auditor',SOURCE/'analysis_tools/audit.py')
hold_module=importlib.util.module_from_spec(spec);spec.loader.exec_module(hold_module)

def native(folder,row,sc):
    p=Vehicle(**sc['vehicle']);cfg=Settings(**sc['settings']);road=Road(sc['terrain'])
    def npz(name):
        with np.load(folder/name) as z:return {k:z[k].copy() for k in z.files}
    physical=npz('physics_trace.npz');raw=npz('mujoco_trace.npz');tel=npz('mujoco_telemetry.npz')
    times=physical['time'];states=physical['state'];weights=physical['weights'];count=len(times)
    assert np.max(abs(times[1:]-raw['time']))<1e-7 and len(raw['time'])==len(tel['time'])
    assert np.max(abs(raw['state']-states[1:]))<1e-10
    model=mj.MjModel.from_xml_path(str(folder/'model.xml'));model.hfield_data[:]=np.load(folder/'hfield.npy');data=mj.MjData(model)
    assert model.nmocap==0 and model.nq==17*len(sc['initial']) and model.opt.timestep==.00125
    refs=[model.site(f'reference_{i}').id for i in range(len(sc['initial']))]
    spin=np.array([[model.joint(f'spin_{i}_{j}').dofadr[0] for j in range(4)] for i in range(len(refs))])
    drives=np.array([[model.actuator(f'drive_{i}_{j}').id for j in range(4)] for i in range(len(refs))])
    steering=np.array([[model.joint(f'steer_{i}_{j}').qposadr[0] for j in range(2)] for i in range(len(refs))])
    steering_v=np.array([[model.joint(f'steer_{i}_{j}').dofadr[0] for j in range(2)] for i in range(len(refs))])
    error=0.;pitch=[];roll=[];positions3=[]
    for q,v,s in zip(raw['qpos'],raw['qvel'],raw['state']):
        data.qpos[:]=q;data.qvel[:]=v;mj.mj_forward(model,data)
        error=max(error,float(np.max(abs(data.site_xpos[refs,:2]-s[:,:2]))));positions3.append(data.site_xpos[refs].copy()+[0,0,1])
    assert error<1e-10;position_error=error
    power=np.sum(np.maximum(raw['ctrl'][:,drives]*raw['qvel'][:,spin],0),axis=-1)
    power_error=float(np.max(abs(power-tel['power'])));assert power_error<1e-8
    assert np.max(abs(raw['qpos'][:,steering]-tel['wheel_angles'][...,:2]))<1e-10
    assert np.max(abs(raw['qvel'][:,steering_v]-tel['wheel_rates'][...,:2]))<1e-10
    support=np.array([independent_support(s[:,:2],w,int(row['candidate']) if row['candidate'] is not None else -1) for s,w in zip(states,weights)])
    values=dict(speed=states[1:,:,3],wheel_angle=abs(tel['wheel_angles']),wheel_rate=abs(tel['wheel_rates']),power=tel['power'],lateral=abs(tel['lateral']),grade=abs(tel['grade']),roll=abs(tel['roll']))
    values['friction']=np.hypot(tel['force']/p.mass,tel['lateral'])/(p.friction*9.81*np.maximum(.1,np.cos(tel['grade'])))
    values['roughness']=road.pose(states[1:].reshape(-1,6),p)['roughness'].reshape(count-1,-1)
    limits=dict(speed=p.speed_max,wheel_angle=p.wheel_angle,wheel_rate=p.wheel_rate,power=p.power,lateral=p.lateral_max,friction=1.,grade=p.grade_max,roll=p.roll_max,roughness=p.roughness_max)
    violations={k:int(np.sum(np.max(v.reshape(count-1,-1),axis=1)>limits[k]+1e-6)) for k,v in values.items()}
    # Initial settled state is included in task/geometry checks. Native limits
    # above start at the first integrated state (50ms); all initial limits are
    # below threshold in this protocol and verified from logged telemetry.
    violations['road']=int(np.sum(np.any((states[...,1]<cfg.road_ymin)|(states[...,1]>cfg.road_ymax),axis=1)))
    violations['support']=int(np.sum((times>=sc['request_time'])&(support<sc['support_floor']-1e-8)))
    h=np.stack((np.cos(states[...,2]),np.sin(states[...,2])),axis=-1);centers=states[...,:2]+p.wheelbase/2*h
    gap=road.hazard_gap(centers.reshape(-1,2),body_radius=np.hypot(p.length/2,p.width/2)).reshape(count,-1)
    violations['hazard']=int(np.sum(np.min(gap,axis=1)<0));violations['collision']=0
    for s,c in zip(states,centers):
        pairs=np.argwhere(np.triu(np.linalg.norm(c[:,None]-c[None,:],axis=-1)<9,1))
        clearance=min((rectangle_gap(s[i],s[j],p) for i,j in pairs),default=1e6)
        violations['collision']+=int(clearance<cfg.clearance)
    assert violations==row['violations'],(row['seed'],row['mode'],violations,row['violations'])
    ref=np.array([reference(sc,t)[0] for t in times]);taskrow=copy.deepcopy(row);taskrow['success']=row['sampled_task_success']
    task=check_task(folder,taskrow,sc,times,states,weights,support,ref,violations);assert task['all_match'],task
    physical_departure=None;settled_after=0.
    if row['release_time'] is not None:
        depart=np.flatnonzero((times>=row['release_time'])&(abs(states[:,5,1]-ref[:,1])>14)&(weights[:,5].sum(axis=1)<1e-10))
        if len(depart):
            first=int(depart[0]);physical_departure=float(times[first]);plan=json.loads((folder/'plan.json').read_text('utf8'))['plan']
            error=np.maximum(np.linalg.norm(states[first:][:,[2,3,4],:2]-ref[first:,None,:]-OFFSETS[[2,3,4]],axis=-1).max(axis=1),np.linalg.norm(states[first:,row['candidate'],:2]-ref[first:]-plan['slot'],axis=-1))
            for okay in (error<=sc['position_tolerance'])&(support[first:]>=sc['support_floor']):settled_after=settled_after+cfg.dt if okay else 0.
    qualified=bool(row['success'] and settled_after>=sc['post_hold'])
    positions3=np.array(positions3);outside=0
    for index,w in enumerate(weights[1:]):
        a,b=np.where(np.triu(w,1)>1e-10)
        outside+=int(np.sum(np.linalg.norm(positions3[index,a]-positions3[index,b],axis=1)>cfg.radio_range+1e-8))
    return dict(native_qpos_projection_max_error=position_error,
        power_reconstruction_max_error=power_error,monitor_counts_match=True,task=task,physical_departure_s=physical_departure,settled_after_physical_departure_s=settled_after,
        qualified_success=qualified,native_frames=len(raw['time']),native_dynamics_steps=row['actual_dynamics_steps'],actual_live_edge_range_exceedances=outside,
        conditional_acceleration_assumption_observed=row['conditional_acceleration_assumption_observed'],native_microstep_violations=row['native_microstep_violations'])

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--base',default='contact_validation_v2');a=ap.parse_args()
    base=ROOT/a.base;data=json.loads((base/'aggregate.json').read_text('utf8'));assert data['complete'];rows=[];proofs=0;matrices=0;plans={};start=time.perf_counter()
    for row in data['results']:
        folder=base/str(row['seed'])/row['mode'];sc=json.loads((folder/'scenario.json').read_text('utf8'))
        n=native(folder,row,sc);h=hold_module.holds(folder,sc)
        for key in ['position_box_failures','future_packet_failures','actual_support_floor_failures','leased_weight_failures']:assert not h[key],(row['seed'],row['mode'],key,h[key])
        qs=json.loads((folder/'gate_queries.json').read_text('utf8'))
        for q in qs:
            assert q['certified']==bool(q['search_certified'] and q['wall_s']<=q['budget_s'])
            if not q['certified']:continue
            proof=json.loads((folder/q['box_proof']).read_text('utf8'));c,r=proof['case'],proof['result'];proofs+=1
            if r.get('max_dims') is not None:matrices+=sum(x['matrices'] for x in recheck(c,r))
            elif r.get('method')=='independent box cone + Young bound':
                if r.get('proof_mask') is not None:
                    from role_portfolio import proof_case
                    c=proof_case(c,r['proof_mask'])
                eta={(i,j):v for i,j,v in r['eta']};g=geometry(c)
                for a in c['ends']:positive_definite(matrix(c,a,eta,g,True));matrices+=1
            else:
                if r.get('proof_mask') is not None:
                    from role_portfolio import proof_case
                    c=proof_case(c,r['proof_mask'])
                matrices+=check(c,dict(status='PASS',root={'passes':True},root_eta=r['eta']))['exact_endpoint_matrices']
        if (folder/'plan.json').exists():
            plan=json.loads((folder/'plan.json').read_text('utf8'))['plan']
            if row['seed'] in plans:assert plan==plans[row['seed']]
            else:plans[row['seed']]=plan
        rows.append(dict(seed=row['seed'],method=row['mode'],native=n,holds=h));save(base/'audit.json',dict(complete=False,rows=rows))
        print('AUDIT',row['seed'],row['mode'],'PASS','qualified',n['qualified_success'],flush=True)
    save(base/'audit.json',dict(complete=True,rows=rows,accepted_proofs=proofs,independently_checked_matrices=matrices,common_plans_equal=True,wall_s=time.perf_counter()-start,
        scope='Recorded 50ms native state and task audits; 1.25ms logged peak limits; all accepted algebraic witnesses. No validated continuous contact inclusion or hardware safety guarantee.'))
if __name__=='__main__':main()
