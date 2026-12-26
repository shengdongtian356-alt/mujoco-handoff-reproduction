from geometry_governor import virtual_offset,packet_ball
"""Actual member lifecycle, independently integrated vehicles, and raw logs."""
import time
import numpy as np
from core import *
from algorithm import choose, transfer_rate, exit_admissible, route_changed
from navigation import FleetNavigator, route_desired
from omrs_adapter import OMRSAdapter
from scalar_governor import ScalarGovernor

PHASES=['cruise','selection','approach','ready_hold','transfer','released','deferred']

def run(sc,out=None,dt=None,mode='algorithm',record=True):
    """Equal-plant nearest-candidate ablation; neither is a paper reproduction."""
    report_mode=mode
    if mode=='guarded_no_forecast':
        mode='guarded';sc=dict(sc,refine_forecast=False)
    if mode not in ['algorithm','nearest','distance_feasible','radio_only','overlap','cooperative','omrs_matched','omrs_native','guarded','geometry_only']:raise ValueError('Unknown documented method')
    sc=dict(sc,method=mode);n=len(sc["initial"]);set_size(n)
    p=Vehicle(**sc['vehicle']);cfg=Settings(**sc['settings'])
    if dt is not None:cfg=replace(cfg,dt=dt)
    road=Road(sc['terrain']);s=np.array(sc['initial']);network=Network(cfg,p,road,sc['seed'],sc.get('loss',.02),n=n)
    navigation=FleetNavigator(sc,p,road)
    reference_governor=ScalarGovernor(vector=sc.get('reference_adapter')=='vrg',reanchor=sc.get('reference_adapter')=='ray_rg',**sc.get('scalar_governor',{})) if sc.get('reference_adapter') in ['srg','vrg','ray_rg'] else None
    adapter=OMRSAdapter(sc,p) if mode.startswith('omrs_') else None
    plan=None;pending=None;alpha=0.;phase='cruise';hold=0.;release=None;exitpath=None;deadline_logged=False
    next_select=sc['request_time'];next_replan=1e9;last_rate=0.;events=[];decisions=[];filter_logs=[];logs=[]
    u=np.zeros((n,2));actual_w=np.zeros((n,n));fresh=np.eye(n,dtype=bool)
    cpu=[];highrate=[];minsupport=1e6;minclear=1e6;minhazard=1e6;maxerror=0.;post_good=0.;maxposterror=0.
    energy=np.zeros(n);violations={k:0 for k in ['collision','hazard','speed','wheel_angle','wheel_rate','power','lateral','friction','road','grade','roll','roughness','support']}
    stop_streak=np.zeros(n);longest_stop=np.zeros(n);quorum_ok=True
    peak={k:0. for k in ['speed','wheel_angle','wheel_rate','power','lateral','friction','grade','roll','roughness']}
    replan_count=0;requests=np.zeros((n,2));used=[[] for _ in range(n)];camera=np.zeros((n,3));axis=camera.copy()
    transfer_active=False;requested_alpha=0.;alpha_queue=[]
    startwall=time.perf_counter()
    for tick in range(round(cfg.duration/cfg.dt)+1):
        t=round(tick*cfg.dt,8)
        if tick%round(cfg.sensing_dt/cfg.dt)==0:
            found,camera,axis=road_detect(s,p,cfg,road);network.update(t,s,found)
        if tick%round(cfg.control_dt/cfg.dt)==0:
            beliefs=[network.belief(i,t,s[i]) for i in range(n)]
            estimates=[{j:extrapolate(q,t) for j,q in b.items()} for b in beliefs]
            fresh=np.zeros((n,n),bool)
            for i,b in enumerate(beliefs):fresh[i,list(b)]=True
            fresh&=fresh.T
            coordinator=2;belief=beliefs[coordinator];known=network.known[coordinator]
            acknowledged=network.availability(coordinator,t)
            leased=network.leases(coordinator,t,belief,cfg.control_dt) if mode=='guarded' else acknowledged
            waiting=[]
            for arrival,value in alpha_queue:
                if arrival<=t+1e-8:
                    if value<=alpha+1e-10:
                        filter_logs.append(dict(time=t,type='commit_noop',requested=value,applied=alpha))
                        continue
                    if mode=='guarded' and plan is not None:
                        allowed,gate=transfer_rate(sc,t,alpha,plan,belief,leased,p,road,known)
                        proposed=min(value,alpha+allowed*cfg.control_dt)
                        filter_logs.append(dict(time=t,type='commit_revalidation',requested=value,applied=proposed,**gate))
                        alpha=max(alpha,proposed)
                    else:alpha=max(alpha,value)
                else:waiting.append((arrival,value))
            alpha_queue=waiting
            if pending is not None and t>=pending[0]-1e-8:
                plan=pending[1];pending=None;phase='approach';next_replan=t+4.
                sc['progress_profile']=plan.get('progress_profile')
                if adapter:
                    observed=np.zeros_like(s);observed[:,:2]=-10000
                    for j,q in estimates[coordinator].items():observed[j]=q
                    adapter.start(plan,observed,t)
                    plan['anchors']=sorted(j if i==plan['candidate'] else i for i,j in adapter.manager.prospective)
                events.append(dict(time=t,type='candidate_selected',candidate=plan['candidate'],anchors=plan['anchors'],slot=plan['slot']))
            if t>=next_select-1e-8 and plan is None and pending is None and t<sc['release_deadline']-sc['planning_budget']-sc['ready_hold']-1/sc['transfer_max_rate']-cfg.packet_delay:
                only=None
                if mode=='nearest':
                    available=[k for k in sc['candidate_ids'] if k in belief]
                    own=estimates[coordinator].get(5)
                    if available and own is not None:only=min(available,key=lambda k:np.linalg.norm(estimates[coordinator][k][:2]-own[:2]))
                phase='selection';proposal,decision=choose(sc,t,belief,known,p,road,only=only)
                if mode=='distance_feasible':
                    viable=[q for q in decision['records'] if q.get('accepted')]
                    if viable:
                        origin=estimates[coordinator][5][:2]
                        proposal=min(viable,key=lambda q:(np.linalg.norm(estimates[coordinator][q['candidate']][:2]-origin),q['cost']))
                        decision['chosen']=dict(candidate=proposal['candidate'],anchors=proposal['anchors'],slot=proposal['slot'],T=proposal['path']['T'],detour=proposal['path']['detour'],cost=proposal['cost'])
                decision['mode']=mode;decision['restricted_candidate']=only
                cpu.append(decision['cpu']);decisions.append(decision);next_select=t+sc['planning_budget']
                if proposal is not None:
                    if decision['cpu']<=sc['planning_budget']:
                        pending=(t+sc['planning_budget'],proposal)
                        events.append(dict(time=t,type='selection_computing',candidate=proposal['candidate'],ready_at=pending[0]))
                    else:events.append(dict(time=t,type='planning_budget_exceeded',cpu=decision['cpu']))
            if plan is None and pending is None and t>=sc['request_time'] and t>=sc['release_deadline']-sc['planning_budget']-sc['ready_hold']-1/sc['transfer_max_rate']-cfg.packet_delay and phase!='deferred':
                phase='deferred';events.append(dict(time=t,type='admission_deferred',reason='no_forecast_feasible_candidate'))
            ref,feed=reference(sc,t)
            if adapter:
                observed=np.zeros_like(s);observed[:,:2]=-10000
                for j,q in estimates[coordinator].items():observed[j]=q
                adapter.update(t,observed,estimates[coordinator])
                _,_,alpha=adapter.graph(t)
            if plan is not None and not transfer_active and not adapter and route_changed(plan,t,known,road,p):
                events.append(dict(time=t,type='new_obstacle_reselection',candidate=plan['candidate']))
                plan=None;pending=None;hold=0.;next_select=t;replan_count+=1
            if plan is not None and release is None:
                k=plan['candidate'];ready=False
                if k in estimates[coordinator]:
                    est=estimates[coordinator][k];err=np.linalg.norm(est[:2]-(ref+plan['slot']))
                    vel=est[3]*np.array([np.cos(est[2]),np.sin(est[2])])
                    ready=err<=sc['position_tolerance'] and np.linalg.norm(vel-feed)<=sc['velocity_tolerance']
                if not transfer_active:
                    hold=hold+cfg.control_dt if ready else 0.
                    phase='ready_hold' if ready else 'approach'
                    if hold>=sc['ready_hold'] or (mode in ['overlap','cooperative','guarded','geometry_only'] and t>=plan['path']['t0']):
                        phase='transfer';events.append(dict(time=t,type='transfer_started',candidate=k))
                        transfer_active=True
                elif mode in ['overlap','cooperative','guarded','geometry_only'] or adapter:
                    hold=hold+cfg.control_dt if ready else 0.
                if transfer_active and not adapter:
                    phase='transfer'
                    last_rate,fl=transfer_rate(sc,t,requested_alpha,plan,belief,leased,p,road,known)
                    filter_logs.append(dict(time=t,alpha=alpha,rate=last_rate,**fl))
                    requested_alpha=min(1.,requested_alpha+cfg.control_dt*last_rate)
                    # Reliable common topology commands are applied at a shared
                    # future timestamp after the same declared radio latency.
                    # Lossy state exchange remains independent of this commit.
                    alpha_queue.append((t+cfg.packet_delay,requested_alpha))
                if alpha>=1-1e-9 and ready and hold>=sc['ready_hold']:
                    # Release needs actual fresh graph support and an observed-ready
                    # branch. Full graph-controller alignment is evaluated below.
                    w,x=graph(plan,1.) if adapter is None else adapter.graph(t)[:2]
                    known_x=np.zeros((n,2));known_x[:]=-10000.
                    for j,q in estimates[coordinator].items():known_x[j]=q[:2]
                    exit_ok,exit_check=exit_admissible(sc,t,s[5],beliefs[5],network.known[5],p,road)
                    if ready and hold>=sc['ready_hold'] and support(known_x,w*acknowledged,plan)>=sc['support_floor'] and exit_ok:
                        release=t;phase='released';k=plan['candidate']
                        if adapter:adapter.leave(t,observed)
                        exitpath=exit_reference(sc,t,s[5])
                        events.append(dict(time=t,type='member_released',vehicle=5,replacement=k))
                if release is None and t>=sc['release_deadline'] and not deadline_logged:
                    phase='deferred';events.append(dict(time=t,type='release_deadline_missed',alpha=alpha))
                    deadline_logged=True
            desired=free_velocity(sc,s,t);w,offset=graph(plan,alpha);actual_w=w*fresh
            if adapter:
                w,offset,alpha=adapter.graph(t);actual_w=w*fresh
            if plan is not None and mode in ['overlap','cooperative','guarded','geometry_only'] and hold<sc['ready_hold']:
                target,_=eval_path(plan['path'],t);offset[plan['candidate']]=target-ref
                if mode in ['guarded','geometry_only'] and plan['candidate'] in estimates[coordinator]:
                    offset[plan['candidate']],geometry_beta=virtual_offset(estimates[coordinator][plan['candidate']][:2],ref,plan['slot'],rule=sc.get('geometry_reference','realized'),planned=target-ref)
                    if reference_governor is not None:
                        offset[plan['candidate']]=reference_governor.update(sc,t,plan,estimates[coordinator],actual_w,p,road,known,alpha=alpha,fresh=fresh)
                    elif sc.get('reference_adapter')=='readiness_geometry':
                        offset[plan['candidate']]=estimates[coordinator][plan['candidate']][:2]-ref
            for i in range(6,n):
                if plan is None or i!=plan['candidate']:
                    desired[i]=navigation.velocity(i,s[i],t,network.known[i])
            for i in [0,1]:
                correction,used[i]=feedback(i,s[i],estimates[i],actual_w,offset,feed,.12)
                desired[i]+=correction-feed
            for i in range(2,6):
                if i==5 and release is not None:continue
                desired[i],used[i]=feedback(i,s[i],estimates[i],actual_w,offset,feed,sc['formation_gain'])
            if plan is not None:
                k=plan['candidate']
                if alpha==0 or (mode in ['overlap','cooperative','guarded','geometry_only'] and hold<sc['ready_hold']):
                    desired[k]=trajectory_velocity(s[k],plan['path'],t,p);used[k]=[]
                    if alpha>0 and mode not in ['guarded','geometry_only']:
                        forming,used[k]=feedback(k,s[k],estimates[k],actual_w,offset,feed,sc['formation_gain'])
                        desired[k]+=alpha*(forming-feed)
                else:desired[k],used[k]=feedback(k,s[k],estimates[k],actual_w,offset,feed,sc['formation_gain'])
            if release is not None:
                desired[5]=trajectory_velocity(s[5],exitpath,t,p);used[5]=[]
            requests=commands(s,desired,p,road)
            paper_accel=np.zeros((n,2))
            if adapter:
                requests,paper_accel=adapter.command(t,observed,desired,road,acknowledged,s)
                if release is not None:requests[5]=commands(s[5],desired[5],p,road)[0]
            # Each vehicle uses only its local/shared hazard map; safety neighbors
            # are delivered packets, never future true trajectories.
            u=requests.copy();flags=np.zeros(n,int)
            for i in range(n):
                own_known=network.known[i]
                near=[q for j,q in estimates[i].items() if j!=i]
                u[i],flags[i]=safety_one(s[i],u[i],near,own_known,road,p)
            # Exogenous small effort disturbance; hidden from admission predictor.
            u[:,0]+=sc['disturbance']*np.sin(.43*t+np.arange(n)*.9)
            u[:,0]=np.clip(u[:,0],-1,1)
        _,q=quantities(s,u,p,road);pose=road.pose(s,p)
        mu=support(s[:,:2],actual_w,plan)
        if t>=sc['request_time']:minsupport=min(minsupport,mu)
        heading=np.c_[np.cos(s[:,2]),np.sin(s[:,2])];centers=s[:,:2]+heading*p.wheelbase/2
        # Enclosing-circle broad phase and exact OBB separating-axis clearance.
        dist=np.linalg.norm(centers[:,None]-centers[None,:],axis=-1)
        pairs=np.argwhere(np.triu(dist<9,1));clear=min((rectangle_gap(s[i],s[j],p) for i,j in pairs),default=1e6)
        hgap=float(road.hazard_gap(centers,body_radius=np.hypot(p.length/2,p.width/2)).min())
        minclear=min(minclear,clear);minhazard=min(minhazard,hgap)
        ref,feed=reference(sc,t);retained=[2,3,4]
        err=float(np.max(np.linalg.norm(s[retained,:2]-(ref+OFFSETS[retained]),axis=1)))
        maxerror=max(maxerror,err)
        if release is not None:
            k=plan['candidate'];membererr=max(err,float(np.linalg.norm(s[k,:2]-(ref+plan['slot']))))
            maxposterror=max(maxposterror,membererr)
            good=membererr<=sc['position_tolerance'] and mu>=sc['support_floor']
            post_good=post_good+cfg.dt if good else 0.
            quorum_ok &= int(np.sum(actual_w.sum(axis=1)>1e-9))>=sc.get('mission_units',6)
        stop_streak=np.where(s[:,3]<.05,stop_streak+cfg.dt,0.);longest_stop=np.maximum(longest_stop,stop_streak)
        values=dict(speed=float(s[:,3].max()),wheel_angle=float(abs(q['wheel_angles']).max()),wheel_rate=float(abs(q['wheel_rates']).max()),
                    power=float(q['power'].max()),lateral=float(abs(q['lateral']).max()),friction=float(q['friction'].max()),
                    grade=float(abs(q['grade']).max()),roll=float(abs(pose['roll']).max()),roughness=float(pose['roughness'].max()))
        limits=dict(speed=p.speed_max,wheel_angle=p.wheel_angle,wheel_rate=p.wheel_rate,power=p.power,
                    lateral=p.lateral_max,friction=1.,grade=p.grade_max,roll=p.roll_max,roughness=p.roughness_max)
        for key,value in values.items():peak[key]=max(peak[key],value);violations[key]+=int(value>limits[key]+1e-6)
        violations['collision']+=int(clear<cfg.clearance);violations['hazard']+=int(hgap<0)
        violations['road']+=int(np.any((s[:,1]<cfg.road_ymin)|(s[:,1]>cfg.road_ymax)))
        violations['support']+=int(t>=sc['request_time'] and mu<sc['support_floor']-1e-8)
        if record and tick%round(cfg.control_dt/cfg.dt)==0:
            belief_states=np.zeros((n,n,6))
            for i,b in enumerate(estimates):
                for j,st in b.items():belief_states[i,j]=st
            target_mu=support(offset,actual_w,plan)
            logs.append(dict(time=t,state=s.copy(),command=u.copy(),request=requests.copy(),weights=actual_w.copy(),
                             alpha=alpha,support=mu,phase=PHASES.index(phase),power=q['power'].copy(),force=q['drive'].copy(),
                             wheel_angles=q['wheel_angles'].copy(),camera=camera.copy(),camera_axis=axis.copy(),
                             known=sorted(network.known[2]),clearance=clear,hazard_gap=hgap,formation_error=err,
                             known_all=[sorted(x) for x in network.known],
                             used=used.copy(),radio=network.radio.copy(),pitch=pose['pitch'].copy(),roll=pose['roll'].copy(),
                             height=pose['z'].copy(),candidate=-1 if plan is None else plan['candidate'],
                             target_offsets=offset.copy(),reference_velocity=feed.copy(),
                             paper_acceleration=paper_accel.copy(),
                             belief_states=belief_states.copy(),desired_velocity=desired.copy(),target_support=target_mu,fresh_mask=fresh.copy()))
        if record:highrate.append((t,s.copy(),actual_w.copy(),u.copy()))
        if tick<round(cfg.duration/cfg.dt):
            energy+=q['power']*cfg.dt;s=step(s,u,cfg.dt,p,road)
    constraint_ok=not any(violations.values())
    departed=release is not None and abs(s[5,1]-ref[1])>14 and actual_w[5].sum()==0
    topology_success=bool(release is not None and release<=sc['release_deadline'] and departed and post_good>=sc['post_hold'] and constraint_ok and quorum_ok)
    initial=np.array(sc['initial']);service=[i for i in range(6,n) if plan is None or i!=plan['candidate']]
    service_goal=sc['speed']*cfg.duration*.6
    service_ok=bool(all(s[i,0]-initial[i,0]>=service_goal for i in service))
    success=topology_success and service_ok
    status='success' if success else 'safe_deferred' if release is None and constraint_ok else 'failure'
    summary=dict(seed=sc['seed'],family=sc['family'],mode=report_mode,scenario_hash=digest(sc),status=status,success=success,
                 release_time=release,deadline=sc['release_deadline'],departed=bool(departed),candidate=None if plan is None else plan['candidate'],
                 anchors=None if plan is None else plan['anchors'],min_support=minsupport,min_clearance=minclear,min_hazard_gap=minhazard,
                 max_formation_error=maxerror,max_post_error=maxposterror,post_good_duration=post_good,violations=violations,peak=peak,
                 energy_j=energy.tolist(),planning_cpu_s=cpu,replans=replan_count,wall_s=time.perf_counter()-startwall,
                 service_progress_m={str(i):float(s[i,0]-initial[i,0]) for i in service},
                 longest_service_stop_s={str(i):float(longest_stop[i]) for i in service},mission_units=sc.get('mission_units',6),quorum_ok=bool(quorum_ok),
                 topology_success=topology_success,service_ok=service_ok,service_goal_progress_m=service_goal,
                 navigation_events=navigation.events)
    summary['fleet_progress_m']=float(np.mean(s[:5,0]-initial[:5,0]))
    summary['fleet_progress_fraction']=summary['fleet_progress_m']/(sc['speed']*cfg.duration)
    summary['progress_profile']=sc.get('progress_profile')
    summary['fleet_progress_ok']=summary['fleet_progress_fraction']>=.85
    summary['admission_declared']=any(e['type']=='candidate_selected' for e in events)
    summary['false_accept']=bool(summary['admission_declared'] and (release is None or release>sc['release_deadline']))
    summary['predicted_release']=None if plan is None else plan.get('predicted_release')
    summary['prediction_error_s']=None if release is None or plan.get('predicted_release') is None else release-plan['predicted_release']
    summary['certification_unavailable_samples']=sum(not q.get('interval',{}).get('feasible',True) for q in filter_logs)
    summary['success']=summary['success'] and summary['fleet_progress_ok']
    summary['status']='success' if summary['success'] else 'safe_deferred' if release is None and constraint_ok else 'failure'
    if adapter:summary['omrs']=adapter.metadata()
    if adapter and adapter.failures:
        summary['success']=False;summary['status']='failure'
    if out:
        out=Path(out);save(out/'scenario.json',sc);save(out/'summary.json',summary);save(out/'events.json',events+network.events)
        save(out/'reference_governor.json',[] if reference_governor is None else reference_governor.logs)
        save(out/'plan.json',dict(plan=plan,exit_path=exitpath))
        save(out/'decisions.json',decisions);save(out/'transfer_filter.json',filter_logs)
        save(out/'navigation_events.json',navigation.events)
        if highrate:
            np.savez_compressed(out/'physics_trace.npz',time=np.array([q[0] for q in highrate]),
                state=np.array([q[1] for q in highrate]),weights=np.array([q[2] for q in highrate]),command=np.array([q[3] for q in highrate]))
        if logs:
            numeric=[k for k in logs[0] if k not in ['known','used','known_all']]
            np.savez_compressed(out/'trajectory.npz',**{k:np.array([z[k] for z in logs]) for k in numeric})
            save(out/'information_log.json',[dict(time=z['time'],known=z['known'],known_all=z['known_all'],used=z['used']) for z in logs])
    return summary

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--seed',type=int,default=101);parser.add_argument('--family',default='nominal');parser.add_argument('--out',default='development/101');parser.add_argument('--mode',choices=['algorithm','nearest','distance_feasible'],default='algorithm')
    args=parser.parse_args();result=run(scenario(args.seed,args.family),ROOT/args.out,mode=args.mode);print(json.dumps(result,ensure_ascii=False))
