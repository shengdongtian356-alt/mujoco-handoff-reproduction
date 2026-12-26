"""Independent 50 ms trace checks and causal hold-enclosure audit.

No planning/controller is rerun. Support matrices are reconstructed from
incidence/projector contributions, independent of fast_support.py.
"""
import json,argparse
import numpy as np
from core import ROOT,Vehicle,Settings,Road,save,OFFSETS,reference
from plant.physics import quantities,rectangle_gap
from plant.kinematics import ground_motion

def independent_support(x,w,candidate):
    retained=[2,3,4];optional=[j for j in [5,candidate] if j>=0 and j not in retained and w[j].sum()>1e-10]
    nodes=retained+list(dict.fromkeys(optional));B=np.zeros((2*len(nodes),2*len(nodes)))
    for i,j in np.argwhere(np.triu(w,1)>1e-12):
        delta=x[j]-x[i];g=delta/max(np.linalg.norm(delta),1e-12)
        D=w[i,j]*(np.eye(2)-np.outer(g,g));S=np.zeros((2,2*len(nodes)))
        if i in nodes:S[:,2*nodes.index(i):2*nodes.index(i)+2]+=np.eye(2)
        if j in nodes:S[:,2*nodes.index(j):2*nodes.index(j)+2]-=np.eye(2)
        B+=S.T@D@S
    short=B[:6,:6]
    if len(nodes)>3:short=short-B[:6,6:]@np.linalg.pinv(B[6:,6:],rcond=1e-10)@B[6:,:6]
    return max(0.,float(np.linalg.eigvalsh((short+short.T)/2)[0]))

def independent_certificate_margin(entry,alpha,candidate,anchors,floor):
    """Rebuild logged sufficient matrix with independent incidence assembly.

    Check the logged interval endpoints, not just the realized sampled floor.
    No support_certificate or controller function is used here.
    """
    coordinate_nodes=[2,3,4,5,candidate]
    positions=dict(zip(entry['certificate_nodes'],np.asarray(entry['centers'])))
    radii=np.asarray(entry['radii'])
    info=entry['interval'];individual={(int(i),int(j)):k for i,j,k in info.get('edge_kappas',[])}
    leased={tuple(edge) for edge in entry['leased_edges']}
    edges=[(i,j,1.) for i,j in [(0,1),(0,2),(0,3),(1,2),(1,3),(2,3),(2,4)]]
    edges += [(i,5,1.-alpha) for i in [2,3,4]]
    edges += [(min(candidate,j),max(candidate,j),alpha) for j in anchors]
    B=np.zeros((10,10))
    for i,j,weight in edges:
        if weight<=1e-12 or (i,j) not in leased:continue
        delta=positions[j]-positions[i];distance=np.linalg.norm(delta)
        if distance<1e-9:return float('-inf')
        g=delta/distance;ratio=(radii[i]+radii[j])/distance
        P=np.eye(2)-np.outer(g,g)
        if ratio>=1:lower=np.zeros((2,2))
        elif ratio==0:lower=P
        else:
            k=individual.get((i,j),info.get('kappa',.15))
            if not 0<k<1:return float('-inf')
            lower=(1.-k)*(1.-ratio**2)*P-(1./k-1.)*ratio**2*np.outer(g,g)
        incidence=np.zeros((2,10))
        for node,sign in [(i,1.),(j,-1.)]:
            if node in coordinate_nodes:
                index=coordinate_nodes.index(node);incidence[:,2*index:2*index+2]=sign*np.eye(2)
        B+=weight*incidence.T@lower@incidence
    B[:6,:6]-=floor*np.eye(6)
    return float(np.linalg.eigvalsh((B+B.T)/2)[0])

def audit(row,base=None):
    folder=(ROOT/'validation' if base is None else base)/str(row['seed'])/row['mode']
    sc=json.loads((folder/'scenario.json').read_text(encoding='utf8'));p=Vehicle(**sc['vehicle']);cfg=Settings(**sc['settings']);road=Road(sc['terrain'])
    with np.load(folder/'physics_trace.npz') as z:
        times=z['time'];states=z['state'];weights=z['weights'];commands=z['command']
    with np.load(folder/'trajectory.npz') as z:
        raw=z['support'];reportedpower=z['power'];candidates=z['candidate'];loggedtime=z['time']
        paper=z['paper_acceleration'];des=z['target_offsets'];belief=z['belief_states'][:,2,:,:2];fresh=z['fresh_mask'][:,2,:]
    candidate=int(row['candidate']) if row['candidate'] is not None else -1
    support=np.array([independent_support(s[:,:2],w,candidate) for s,w in zip(states,weights)])
    rhs,q=quantities(states.reshape(-1,6),commands.reshape(-1,2),p,road)
    n=states.shape[1];pitchpose=road.pose(states.reshape(-1,6),p)
    violations={k:0 for k in row['violations']}
    values=dict(speed=states[...,3],wheel_angle=abs(q['wheel_angles']).reshape(len(times),n,4),
        wheel_rate=abs(q['wheel_rates']).reshape(len(times),n,4),power=q['power'].reshape(len(times),n),
        lateral=abs(q['lateral']).reshape(len(times),n),friction=q['friction'].reshape(len(times),n),
        grade=abs(q['grade']).reshape(len(times),n),roll=abs(pitchpose['roll']).reshape(len(times),n),roughness=pitchpose['roughness'].reshape(len(times),n))
    limits=dict(speed=p.speed_max,wheel_angle=p.wheel_angle,wheel_rate=p.wheel_rate,power=p.power,lateral=p.lateral_max,
        friction=1.,grade=p.grade_max,roll=p.roll_max,roughness=p.roughness_max)
    for key,value in values.items():violations[key]=int(np.sum(np.max(value.reshape(len(times),-1),axis=1)>limits[key]+1e-6))
    violations['road']=int(np.sum(np.any((states[...,1]<cfg.road_ymin)|(states[...,1]>cfg.road_ymax),axis=1)))
    violations['support']=int(np.sum((times>=sc['request_time'])&(support<sc['support_floor']-1e-8)))
    h=np.stack((np.cos(states[...,2]),np.sin(states[...,2])),axis=-1);centers=states[...,:2]+p.wheelbase/2*h
    hazard=road.hazard_gap(centers.reshape(-1,2),body_radius=np.hypot(p.length/2,p.width/2)).reshape(len(times),n)
    violations['hazard']=int(np.sum(np.min(hazard,axis=1)<0));min_gap=1e6
    for s,c in zip(states,centers):
        pairs=np.argwhere(np.triu(np.linalg.norm(c[:,None]-c[None,:],axis=-1)<9,1))
        gap=min((rectangle_gap(s[i],s[j],p) for i,j in pairs),default=1e6)
        min_gap=min(min_gap,gap);violations['collision']+=int(gap<cfg.clearance)
    ref=np.array([reference(sc,t)[0] for t in times]);peak=float(np.linalg.norm(states[:,[2,3,4],:2]-ref[:,None,:]-OFFSETS[[2,3,4]],axis=-1).max())
    telemetry=np.rint(loggedtime/cfg.dt).astype(int)
    result=dict(seed=row['seed'],mode=row['mode'],group=row['group'],fleet_size=n,samples=len(times),
        support_reconstruction_max_error=float(abs(support[telemetry]-raw).max()),
        power_reconstruction_max_error=float(abs(values['power'][telemetry]-reportedpower).max()),
        constraint_counts=violations,monitor_counts_match=violations==row['violations'],min_body_gap=min_gap,
        peak_retained_error=peak,peak_error_match=abs(peak-row['max_formation_error'])<1e-9,
        measured_coordinator_error_max=float(np.linalg.norm(belief-states[telemetry,:,:2],axis=-1)[fresh].max()),
        highrate_scope='All saved 50 ms samples; not a continuous collision proof')
    # Cache-based feedback may remain meaningful outside current radio range;
    # report that separately instead of calling every cached edge a live link.
    antenna=np.concatenate((states[...,:2],(road.height(states[...,0],states[...,1])+1.)[...,None]),axis=-1)
    edges=np.argwhere(np.triu(np.max(weights,axis=0),1)>1e-9)
    if len(edges):
        distance=np.linalg.norm(antenna[:,edges[:,1]]-antenna[:,edges[:,0]],axis=-1)
        active=weights[:,edges[:,0],edges[:,1]]>1e-9
        excess=np.where(active,np.maximum(0.,distance-cfg.radio_range),0.)
        outside=active&(distance>cfg.radio_range+1e-9)
        result['active_edge_radio_range']=dict(outside_edge_samples=int(outside.sum()),outside_time_samples=int(np.any(outside,axis=1).sum()),
            max_excess_m=float(excess.max(initial=0)),scope='Actual rear-reference 3D antenna distances at 50 ms samples. Cached data validity is distinct from a live in-range radio link.')
    else:result['active_edge_radio_range']=dict(outside_edge_samples=0,outside_time_samples=0,max_excess_m=0.,scope='No active edges')
    if row['mode'].startswith('omrs'):
        velocity,acc,_,_=ground_motion(states.reshape(-1,6),p,road);velocity=velocity.reshape(len(times),n,2);acc=acc.reshape(len(times),n,2)
        apar=np.sum(acc*h,axis=-1);vh=np.sum(velocity*h,axis=-1);k=np.tan(states[...,4])/p.wheelbase
        steer_rate=rhs[:,4].reshape(len(times),n);yaw_rate=rhs[:,2].reshape(len(times),n)
        yaw_acc=apar*k+vh*steer_rate/(p.wheelbase*np.cos(states[...,4])**2)
        left=np.stack((-h[...,1],h[...,0]),axis=-1);ell=sc['omrs_config']['lookahead']
        zacc=acc+ell*(yaw_acc[...,None]*left-yaw_rate[...,None]**2*h)
        error=np.linalg.norm(zacc[telemetry]-paper,axis=-1)
        controlled=[2,3,4,5]+([] if candidate<0 else [candidate])
        active=np.sum(weights[telemetry],axis=-1)>1e-9;mask=np.zeros_like(active);mask[:,controlled]=True;mask &= active
        result['omrs_final_actuator_virtual_acceleration_error']=dict(max=float(error[mask].max(initial=0)),rms=float(np.sqrt(np.mean(error[mask]**2))),
            scope='Includes downstream safety, disturbance, actuator lag, saturation and terrain; published ideal point stability is not inherited')
    if row['mode'] in ['realized','planned','srg','vrg','ray_rg','readiness_geometry','guarded','guarded_no_forecast','local_realized','local_planned','assumed_realized','global_realized','fixed_realized','fixed_planned','bound_local_realized','bound_global_realized','stress_realized','stress_planned']:
        filters=json.loads((folder/'transfer_filter.json').read_text(encoding='utf8'));by_time={}
        for entry in filters:
            if entry.get('type')=='commit_revalidation':by_time[entry['time']]=entry
        holds=0;advancing=0;certified=0;enclosure_fail=[];leased_edge_fail=[];support_fail=[];max_excess=0.
        matrix_fail=[];minimum_endpoint_margin=0.
        for t,entry in by_time.items():
            holds+=1;advancing+=int(entry['applied']>entry.get('interval',{}).get('lower',entry['applied'])+1e-9)
            if not entry.get('interval',{}).get('feasible') or 'centers' not in entry:continue
            certified+=1;all_nodes=entry['certificate_nodes']
            margins=[independent_certificate_margin(entry,a,candidate,row['anchors'],sc['support_floor']+.002)
                     for a in [entry['interval']['lower'],entry['interval']['upper']]]
            minimum_endpoint_margin=min(minimum_endpoint_margin,*margins)
            if min(margins)<-2e-9:matrix_fail.append(dict(time=t,margins=margins))
            # Independently reconstruct the declared role graph's required
            # weights, rather than excluding an edge already missing in truth.
            required=np.zeros((n,n));alpha=float(entry['applied'])
            for i,j in [(0,1),(0,2),(0,3),(1,2),(1,3),(2,3),(2,4)]:required[i,j]=required[j,i]=1.
            for i,j in [(2,5),(3,5),(4,5)]:required[i,j]=required[j,i]=1-alpha
            for j in row['anchors']:required[candidate,j]=required[j,candidate]=alpha
            needed=[(i,j) for i,j in entry['leased_edges'] if required[i,j]>1e-12]
            active_nodes=set(j for edge in needed for j in edge)
            nodes=[j for j in all_nodes if j in active_nodes]
            radii=np.array(entry['radii'])[nodes]
            center=np.array(entry['centers'])[[all_nodes.index(j) for j in nodes]]
            ids=np.flatnonzero((times>=t-1e-8)&(times<t+cfg.control_dt-1e-8))
            feed=reference(sc,t)[1]
            enclosure_ids=np.flatnonzero((times>=t-1e-8)&(times<=t+cfg.control_dt+1e-8))
            excess=np.linalg.norm(states[enclosure_ids][:,nodes,:2]-(times[enclosure_ids]-t)[:,None,None]*feed-center[None],axis=-1)-radii
            largest=float(excess.max(initial=0));max_excess=max(max_excess,largest)
            if largest>1e-8:enclosure_fail.append(dict(time=t,excess=largest))
            # Only leased edges with nonzero current weights are relevant to
            # the frozen hold matrix. Optional branches vanish at endpoints.
            if any(np.any(weights[ids,i,j]<required[i,j]-1e-9) for i,j in needed):leased_edge_fail.append(t)
            if np.any(support[ids]<sc['support_floor']+.002-1e-8):support_fail.append(t)
        result['commit_certificate']=dict(holds=holds,advancing_holds=advancing,certifiable_holds=certified,
            independently_rebuilt_endpoint_failures=matrix_fail,minimum_rebuilt_endpoint_margin=minimum_endpoint_margin,
            sampled_enclosure_failures=enclosure_fail,leased_active_edge_failures=leased_edge_fail,
            sampled_floor_failures=support_fail,max_enclosure_excess=max_excess,
            scope='A posteriori hold enclosure and cached-edge check; sampled inclusion is evidence, not proof of global jerk bounds')
        velocity,acc,_,_=ground_motion(states.reshape(-1,6),p,road);acc=acc.reshape(len(times),n,2)
        jerk=np.linalg.norm(np.diff(acc,axis=0),axis=-1)/cfg.dt
        certificate_jerk=jerk[:,[0,1,2,3,4,5]+([] if candidate<0 else [candidate])]
        result['measured_ground_jerk']=dict(max_all_vehicles=float(jerk.max()),max_certificate_nodes=float(certificate_jerk.max()),
            exceed_samples_certificate_nodes=int(np.sum(certificate_jerk>sc['ground_jerk_bound'])),
            exceed_samples_all_vehicles=int(np.sum(jerk>sc['ground_jerk_bound'])),assumed_bound=sc['ground_jerk_bound'],
            scope='Finite differences on 50 ms samples; stopping creates nonsmooth acceleration and can invalidate Taylor assumptions')
    from task_audit import check_task
    result['task_contract']=check_task(folder,row,sc,times,states,weights,support,ref,violations)
    return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--partial',action='store_true');args=ap.parse_args()
    if not args.partial:
        from run_port_fast_gated import main as run_fast_gated
        run_fast_gated()
    a=json.loads((ROOT/'validation'/'aggregate.json').read_text(encoding='utf8'))
    if not a['complete'] and not args.partial:raise RuntimeError('Frozen study incomplete')
    supplement_path=ROOT/'port_consistency/aggregate.json'
    if supplement_path.exists():
        supplement=json.loads(supplement_path.read_text(encoding='utf8'))
        if not supplement['complete'] and not args.partial:raise RuntimeError('Coordinate-consistency follow-up incomplete')
        a['results']+=supplement['results']
    defaults_path=ROOT/'port_defaults/aggregate.json'
    if defaults_path.exists():
        defaults=json.loads(defaults_path.read_text(encoding='utf8'))
        if not defaults['complete'] and not args.partial:raise RuntimeError('Author-default membership check incomplete')
        a['results']+=defaults['results']
    fast_path=ROOT/'port_fast_gated/aggregate.json'
    if fast_path.exists():
        fast=json.loads(fast_path.read_text(encoding='utf8'))
        if not fast['complete'] and not args.partial:raise RuntimeError('Fast gated adapter check incomplete')
        a['results']+=fast['results']
    folder=ROOT/'independent_audit';folder.mkdir(exist_ok=True);checks=[]
    for row in a['results']:
        path=folder/str(row['seed'])/(row['mode']+'.json')
        check=json.loads(path.read_text(encoding='utf8')) if path.exists() else None
        if check is None or 'active_edge_radio_range' not in check or ('commit_certificate' in check and ('independently_rebuilt_endpoint_failures' not in check['commit_certificate'] or 'exceed_samples_certificate_nodes' not in check['measured_ground_jerk'])):
            alternate=ROOT/'port_consistency/validation' if row['mode']=='omrs_consistent' else ROOT/'port_defaults/validation' if row['mode']=='omrs_author_defaults' else ROOT/'port_fast_gated/validation' if row['mode']=='omrs_fast_gated' else None
            check=audit(row,alternate);save(path,check)
        checks.append(check)
        print(row['seed'],row['mode'],check['monitor_counts_match'],check.get('commit_certificate',{}).get('max_enclosure_excess'),flush=True)
    guarded=[r for r in checks if 'commit_certificate' in r]
    summary=dict(executions=len(checks),support_max_reconstruction_error=max(r['support_reconstruction_max_error'] for r in checks),
        power_max_reconstruction_error=max(r['power_reconstruction_max_error'] for r in checks),all_monitor_counts_match=all(r['monitor_counts_match'] for r in checks),
        all_peak_errors_match=all(r['peak_error_match'] for r in checks),
        certifiable_commit_holds=sum(r['commit_certificate']['certifiable_holds'] for r in guarded),
        commit_holds=sum(r['commit_certificate']['holds'] for r in guarded),
        enclosure_failed_holds=sum(len(r['commit_certificate']['sampled_enclosure_failures']) for r in guarded),
        leased_edge_failed_holds=sum(len(r['commit_certificate']['leased_active_edge_failures']) for r in guarded),
        support_floor_failed_holds=sum(len(r['commit_certificate']['sampled_floor_failures']) for r in guarded),
        certificate_matrix_failed_holds=sum(len(r['commit_certificate']['independently_rebuilt_endpoint_failures']) for r in guarded),
        minimum_rebuilt_endpoint_margin=min(r['commit_certificate']['minimum_rebuilt_endpoint_margin'] for r in guarded),
        measured_jerk_exceeds_assumption_runs=sum(r['measured_ground_jerk']['exceed_samples_all_vehicles']>0 for r in guarded),
        measured_jerk_exceeds_certificate_node_runs=sum(r['measured_ground_jerk']['exceed_samples_certificate_nodes']>0 for r in guarded),
        active_edge_radio_range={m:dict(executions=sum(r['mode']==m for r in checks),
            outside_range_runs=sum(r['active_edge_radio_range']['outside_edge_samples']>0 for r in checks if r['mode']==m),
            outside_edge_samples=sum(r['active_edge_radio_range']['outside_edge_samples'] for r in checks if r['mode']==m),
            max_excess_m=max(r['active_edge_radio_range']['max_excess_m'] for r in checks if r['mode']==m)) for m in sorted({r['mode'] for r in checks})},
        scope='Independent sampled full-trace audit; conditional certificate does not imply completion or vehicle stability')
    save(folder/'checks.json',checks);save(folder/'summary.json',summary);print(summary)

if __name__=='__main__':main()
