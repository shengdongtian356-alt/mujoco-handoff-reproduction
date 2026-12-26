from geometry_governor import virtual_offset,packet_ball
from local_enclosure import cached_local_ball,global_ball
"""Joint candidate / route / support selection and observed readiness transfer.

Finite-library constrained prediction, not a globally optimal MPC solver.
The trajectory forecast is nominal. A separate exact graph-support identity
certifies the desired geometric transfer, not the nonlinear vehicle motion.
"""
import time
import core as core_module
import numpy as np
from core import *
from navigation import route_desired
from progress import batch_progress,progress
from support_certificate import admissible_interval,conditional_progress_window
from fast_support import support_batch
from support_certificate import margin,tuned_interval
from plant.kinematics import ground_motion

def observed_state(belief,t,n=None):
    ids=sorted(belief);s=np.zeros((n if n is not None else core_module.VEHICLE_COUNT,6))
    # Missing remote agents are not invented at their hidden true positions.
    # A distant sentinel excludes them from the nominal local forecast.
    # Online collision avoidance remains necessary; this is no uncertainty certificate.
    s[:,:2]=-10000.
    for j in ids:s[j]=extrapolate(belief[j],t)
    return s,ids

def predictor(sc,t,initial,paths,p,road,known,dt=.25,certified=False):
    """Batch full 12-car forecasts; unknown hazards and future random intents excluded."""
    n=len(initial);m=len(paths);s=np.repeat(initial[None],m,axis=0);arrival=np.zeros(m);hold=np.zeros(m)
    gap=np.full(m,1e6);hazard=np.full(m,1e6);energy=np.zeros(m);tracking=np.zeros(m)
    maxspeed=np.zeros(m);maxangle=np.zeros(m);maxgrade=np.zeros(m);maxlink=np.zeros(m)
    ids=np.array([q['candidate'] for q in paths]);end=np.array([q['path']['t0']+q['path']['T'] for q in paths]);bi=np.arange(m)
    horizon=min(max(end)-t+6.+18.+3.,sc['release_deadline']-t+4.)
    # Public road trend, with ONLY obstacles currently in received shared map.
    desc=dict(road.description);desc['hazards']=[h for h in road.hazards if h['id'] in known]
    if sc.get('elevation_information')=='surveyed_height_field':
        desc['hazards']=[h for h in road.hazards if h['kind']!='rock' or h['id'] in known]
    nominal=Road(desc);w,offset=graph(None,0.)
    velocity=initial[:,3,None]*np.c_[np.cos(initial[:,2]),np.sin(initial[:,2])]
    history=[s.copy()];delay=max(1,round(sc['settings']['packet_delay']/dt))
    alpha=np.zeros(m);exitpaths=[None]*m;release=np.zeros(m)
    offset_batch=np.array([graph(q,1.)[1] for q in paths])
    delta_offset=offset_batch[:,None]-offset_batch[:,:,None]
    gg=delta_offset/np.maximum(np.linalg.norm(delta_offset,axis=-1,keepdims=True),1e-9)
    projections=np.eye(2)-gg[...,None]*gg[...,None,:]
    oldw=np.array([graph(q,0.)[0] for q in paths]);dw=np.array([graph(q,1.)[0] for q in paths])-oldw
    coeff=np.array([q['path']['coeff'] for q in paths]);pt0=np.array([q['path']['t0'] for q in paths]);pT=np.array([q['path']['T'] for q in paths]);detour=np.array([q['path'].get('detour',0.) for q in paths])
    exitcoeff=np.zeros((m,6,2));exitt0=np.zeros(m);exitT=np.full(m,18.);exitdetour=np.zeros(m)
    for kk in range(round(horizon/dt)+1):
        now=t+kk*dt;ref,feed=batch_progress(sc,now,paths)
        desired=route_desired(sc,s,now,known,p,nominal)
        for i in [0,1]:desired[:,i]=path_velocity(s[:,i],ref+offset[i],feed)
        stale=history[max(0,len(history)-1-delay)].copy();reported=stale.copy()
        age=min(delay,len(history)-1)*dt
        stale[...,:2]+=age*stale[...,3,None]*np.stack((np.cos(stale[...,2]),np.sin(stale[...,2])),axis=-1)
        if certified:
            vv,aa,ss,yy=ground_motion(reported.reshape(-1,6),p,nominal)
            stale[...,:2]=reported[...,:2]+age*vv.reshape(m,n,2)+.5*age*age*aa.reshape(m,n,2)
            stale[...,3]=np.maximum(0.,reported[...,3]+age*ss.reshape(m,n));stale[...,2]=reported[...,2]+age*yy.reshape(m,n)
        weights=oldw+alpha[:,None,None]*dw
        if sc.get('method') in ['overlap','cooperative','guarded','geometry_only']:
            # Intermediate bearing targets follow the public approach curve.
            # This does not command a lateral translation of any car.
            for b,q in enumerate(paths):
                offset_batch[b,ids[b]]=q['slot']
                if now>=pt0[b] and not arrival[b]:
                    target,_=eval_path(q['path'],now)
                    offset_batch[b,ids[b]]=target-ref[b]
                if sc.get('method') in ['guarded','geometry_only'] and now>=pt0[b] and hold[b]<sc['ready_hold']:
                    offset_batch[b,ids[b]],_=virtual_offset(stale[b,ids[b],:2],ref[b],q['slot'],rule=sc.get('geometry_reference','realized'),planned=eval_path(q['path'],now)[0]-ref[b])
            delta_offset=offset_batch[:,None]-offset_batch[:,:,None]
            gg=delta_offset/np.maximum(np.linalg.norm(delta_offset,axis=-1,keepdims=True),1e-9)
            projections=np.eye(2)-gg[...,None]*gg[...,None,:]
        relative=s[:,:,None,:2]-stale[:,None,:,:2]
        corr=np.einsum('bij,bijdk,bijk->bid',weights,projections,relative)
        degrees=np.maximum(weights.sum(axis=-1),1e-9)
        formation=feed[:,None,:]-sc['formation_gain']*corr/degrees[...,None]
        desired[:,2:6]=formation[:,2:6]
        approach=trajectory_velocity_batch(s[bi,ids],coeff,pt0,pT,detour,now,p)
        moving=(now>=pt0)&(alpha==0);following=alpha>0
        if sc.get('method') in ['overlap','cooperative','guarded','geometry_only']:
            moving=(now>=pt0)&(arrival==0);following=(alpha>0)&(arrival>0)
            if certified:
                moving=(now>=pt0)&(hold<sc['ready_hold'])
                following=(alpha>0)&(hold>=sc['ready_hold'])
        desired[bi[moving],ids[moving]]=approach[moving]
        if sc.get('method') in ['overlap','cooperative']:
            desired[bi[moving],ids[moving]]+=alpha[moving,None]*(formation[bi[moving],ids[moving]]-feed[moving])
        desired[bi[following],ids[following]]=formation[bi[following],ids[following]]
        leaving=release>0
        if leaving.any():desired[leaving,5]=trajectory_velocity_batch(s[leaving,5],exitcoeff[leaving],exitt0[leaving],exitT[leaving],exitdetour[leaving],now,p)
        desired*=np.minimum(1,2.6/np.maximum(np.linalg.norm(desired,axis=-1,keepdims=True),1e-9))
        flat=s.reshape(-1,6);u=commands(flat,desired.reshape(-1,2),p,nominal).reshape(m,n,2)
        u,flags=safety_batch(s,u,p,nominal,known)
        _,quant=quantities(flat,u.reshape(-1,2),p,nominal)
        ego=s[bi,ids];heading=np.c_[np.cos(ego[:,2]),np.sin(ego[:,2])]
        centers=s[...,:2]+p.wheelbase/2*np.stack((np.cos(s[...,2]),np.sin(s[...,2])),axis=-1)
        ec=centers[bi,ids];distance=np.linalg.norm(centers-ec[:,None],axis=-1)
        distance[bi,ids]=1e6
        # Conservative enclosing circles, explicitly different from exact OBB audit.
        exitcenter=centers[:,5];exitdistance=np.linalg.norm(centers-exitcenter[:,None],axis=-1);exitdistance[:,5]=1e6
        gap=np.minimum(gap,np.minimum(distance.min(axis=1),exitdistance.min(axis=1))-2*np.hypot(p.length/2,p.width/2))
        hazard=np.minimum(hazard,nominal.hazard_gap(ec,known,body_radius=np.hypot(p.length/2,p.width/2)))
        target=ref+np.array([q['slot'] for q in paths]);error=np.linalg.norm(ego[:,:2]-target,axis=1)
        verr=np.linalg.norm(ego[:,3,None]*heading-feed,axis=1)
        ready=(now>=pt0)&(error<sc['position_tolerance']-.1)&(verr<sc['velocity_tolerance']-.04)
        hold=np.where(ready,hold+dt,0);first=(arrival==0)&(hold>=sc['ready_hold']);arrival[first]=now
        if sc.get('method') in ['overlap','cooperative','guarded','geometry_only']:
            target_alpha=np.minimum(.95,alpha+sc['transfer_max_rate']*dt)
            eligible=(now>=pt0)&(arrival==0)&(support_batch(s,paths,target_alpha)>=sc['support_floor']+.002)
            if not certified:alpha[eligible]=target_alpha[eligible]
        if certified:
            for b in range(m):
                if now<pt0[b] or release[b]:continue
                beliefs={j:dict(time=now-age,state=reported[b,j].copy(),ground_velocity=vv.reshape(m,n,2)[b,j],
                    ground_acceleration=aa.reshape(m,n,2)[b,j],speed_rate=ss.reshape(m,n)[b,j],yaw_rate=yy.reshape(m,n)[b,j]) for j in range(n)}
                # The manager's own state is local and current.
                own_v,own_a,own_s,own_y=ground_motion(s[b,2:3],p,nominal)
                beliefs[2]=dict(time=now,state=s[b,2].copy(),ground_velocity=own_v[0],ground_acceleration=own_a[0],speed_rate=own_s[0],yaw_rate=own_y[0])
                mask=np.linalg.norm(s[b,:,None,:2]-s[b,None,:,:2],axis=-1)<sc['settings']['radio_range']-1.
                rate,_=transfer_rate(sc,now,float(alpha[b]),paths[b],beliefs,mask,p,nominal,known)
                alpha[b]=min(1.,alpha[b]+rate*dt)
        for b in range(m):
            if arrival[b] and not release[b]:
                if not certified:alpha[b]=min(1.,alpha[b]+sc['transfer_max_rate']*dt)
                settle=(1/sc['transfer_max_rate']) if sc.get('method') not in ['overlap','cooperative','guarded','geometry_only'] else .1
                held_now=(not certified) or (ready[b] and hold[b]>=sc['ready_hold'])
                if alpha[b]>=1 and held_now and now>=arrival[b]+settle+sc['settings']['packet_delay']:
                    release[b]=now;exitpaths[b]=exit_reference(sc,now,s[b,5])
                    exitcoeff[b]=exitpaths[b]['coeff'];exitt0[b]=now
        tracking=np.maximum(tracking,np.where(now>=end,error,0))
        power=quant['power'].reshape(m,n)[bi,ids];energy+=dt*power
        maxspeed=np.maximum(maxspeed,ego[:,3]);maxangle=np.maximum(maxangle,abs(quant['wheel_angles'].reshape(m,n,4)[bi,ids]).max(axis=1))
        maxgrade=np.maximum(maxgrade,abs(quant['grade'].reshape(m,n)[bi,ids]))
        pair_dist=np.linalg.norm(centers[:,:,None]-centers[:,None,:],axis=-1)
        maxlink=np.maximum(maxlink,np.max(np.where(weights>1e-9,pair_dist,0),axis=(1,2)))
        if kk<round(horizon/dt):
            s=step(flat,u.reshape(-1,2),dt,p,nominal).reshape(m,n,6);history.append(s.copy())
            if len(history)>delay+2:history.pop(0)
    return dict(arrival=arrival,clearance=gap,hazard=hazard,energy=energy,tracking=tracking,
                maxspeed=maxspeed,maxangle=maxangle,maxgrade=maxgrade,maxlink=maxlink,release=release,terminal=s)

def choose_nominal(sc,t,belief,known,p,road,only=None):
    begin=time.perf_counter();s,ids=observed_state(belief,t);ref,feed=reference(sc,t)
    records=[];paths=[]
    # Account for supervision computation time in simulated motion. Existing
    # team holds its graph while all free agents continue their reported lanes.
    launch=t+sc['planning_budget'];future=s.copy();w,off=graph(None,0.)
    desc=dict(road.description);desc['hazards']=[h for h in road.hazards if h['id'] in known];nominal=Road(desc)
    vx=s[:,3]*np.cos(s[:,2])
    for kk in range(round(sc['planning_budget']/.2)):
        now=t+kk*.2;rr,vv=reference(sc,now);desired=route_desired(sc,future,now,known,p,nominal)
        for i in [0,1]:desired[i]=path_velocity(future[i],rr+OFFSETS[i],vv)
        for i in range(2,6):desired[i]=feedback(i,future[i],{j:future[j] for j in ids},w,off,vv,sc['formation_gain'])[0]
        uu=commands(future,desired,p,nominal);uu,_=safety_batch(future,uu,p,nominal,known)
        future=step(future,uu,.2,p,nominal)
    for k in sc['candidate_ids']:
        if only is not None and k!=only:continue
        if k not in ids:
            records.append(dict(candidate=k,accepted=False,reasons=['no_fresh_state']));continue
        # North merge slot is one row behind: keep the requested north exit
        # corridor clear for the departing member instead of placing its
        # replacement directly across that corridor.
        side=1 if s[k,1]>=0 else -1;slot=np.array([-24. if side>0 else -16.,side*9.])
        profiles=[None]
        if sc.get('method')=='cooperative':profiles += [dict(start=launch,duration=20.,scale=.65)]
        for profile in profiles:
            for T in [8.,10.,12.,16.,20.]:
                transfer_time=1/sc['transfer_max_rate'] if sc.get('method') not in ['overlap','cooperative','guarded','geometry_only'] else .4
                if launch+T+sc['ready_hold']+transfer_time>sc['release_deadline']:
                    records.append(dict(candidate=k,T=T,accepted=False,reasons=['release_deadline']));continue
                for detour in [0.,-3.,3.]:
                    velocity=future[k,3]*np.array([np.cos(future[k,2]),np.sin(future[k,2])])
                    endpos,endvel=progress(sc,launch+T,profile)
                    path=quintic(launch,T,future[k,:2],velocity,endpos+slot,endvel);path['detour']=detour
                    paths.append(dict(candidate=k,slot=slot.tolist(),path=path,progress_profile=profile))
    if not paths:return None,dict(time=t,records=records,known=sorted(known),cpu=time.perf_counter()-begin)
    # Non-received remote agents cannot be invented: exclude their unavailable
    # states from collision prediction, record coverage. Admission needs local
    # cooperative awareness of all agents for the present benchmark.
    if not set(range(6)).issubset(ids):
        return None,dict(time=t,records=records+[dict(accepted=False,reasons=['missing_team_state'],observed=ids)],known=sorted(known),cpu=time.perf_counter()-begin)
    # Shared bounded route beam. Every observed candidate keeps alternatives;
    # this is NOT global optimization over the original complete library.
    # Coarse geometry only orders routes. Admission still needs the full plant
    # forecast, support gate and actual received readiness before release.
    keep=[]
    for candidate in sorted(set(q['candidate'] for q in paths)):
        ranked=[]
        for q in [q for q in paths if q['candidate']==candidate]:
            times=np.linspace(q['path']['t0'],q['path']['t0']+q['path']['T'],25)
            values=[eval_path(q['path'],tt) for tt in times];pos=np.array([v[0] for v in values]);vel=np.array([v[1] for v in values])
            speed=np.linalg.norm(vel,axis=1);acc=np.gradient(vel,times,axis=0)
            curvature=np.abs(vel[:,0]*acc[:,1]-vel[:,1]*acc[:,0])/np.maximum(speed**3,.05)
            angle=np.arctan(p.wheelbase*curvature)
            clearance=nominal.hazard_gap(pos,known,body_radius=np.hypot(p.length/2,p.width/2)).min()
            score=q['path']['T']+8*max(0.,float(speed.max())-2.6)+18*max(0.,float(angle.max())-p.steer_max)+6*max(0.,.5-float(clearance))+.15*abs(q['path']['detour'])
            q['beam_score']=float(score);ranked.append(q)
        keep.extend(sorted(ranked,key=lambda q:q['beam_score'])[:sc.get('routes_per_candidate',3)])
    original_count=len(paths);paths=keep
    for q in paths:
        ranked=[]
        for anchors in ANCHORS:
            a=dict(q,anchors=list(anchors));ww,xx=graph(a,1.);mu=support(xx,ww,a)
            if mu>=sc['support_floor']+.005:ranked.append((mu-.0005*sum(np.linalg.norm(xx[j]-xx[q['candidate']]) for j in anchors),list(anchors)))
        q['anchors']=max(ranked,key=lambda x:x[0])[1]
    result=predictor(sc,t,s,paths,p,road,known)
    viable=[]
    for b,q in enumerate(paths):
        a=float(result['arrival'][b]);base=dict(q);base.update({k:float(result[k][b]) for k in ['clearance','hazard','energy','tracking','maxspeed','maxangle','maxgrade']})
        base['arrival']=a if a else None
        reasons=[]
        if not a:reasons.append('tracking_not_ready')
        estimated_release=float(result['release'][b])
        base['predicted_release']=estimated_release if estimated_release else None
        if not estimated_release or estimated_release+sc.get('nominal_deadline_margin',.5)>sc['release_deadline']:reasons.append('release_deadline')
        if base['clearance']<.55:reasons.append('traffic_clearance')
        if base['hazard']<.25:reasons.append('known_road_hazard')
        if base['maxspeed']>p.speed_max:reasons.append('speed')
        if base['maxgrade']>p.grade_max:reasons.append('grade')
        # All support alternatives are evaluated; route and support jointly ranked.
        for anchors in [q['anchors']]:
            proposal=dict(q,anchors=list(anchors));w,x=graph(proposal,1.)
            mu=support(x,w,proposal);new=graph(proposal,1.)[0]
            why=reasons.copy()
            if mu<sc['support_floor']+.005:why.append('insufficient_bearing_support')
            if result['maxlink'][b]>sc['settings']['radio_range']-1.:why.append('radio_range')
            record=dict(base,anchors=list(anchors),support=mu,reasons=why,accepted=not why,known_at_selection=sorted(known))
            record['cost']=(estimated_release if estimated_release else 1e3)+base['energy']/30000.+.2*len(anchors)+.02*abs(q['path']['detour'])-.1*np.log(max(mu,1e-9))
            records.append(record)
            if not why:viable.append(record)
    chosen=min(viable,key=lambda q:q['cost']) if viable else None
    return chosen,dict(time=t,records=records,known=sorted(known),observed_ids=ids,cpu=time.perf_counter()-begin,
                       original_route_count=original_count,searched_route_count=len(paths),
                       chosen=None if chosen is None else dict(candidate=chosen['candidate'],anchors=chosen['anchors'],slot=chosen['slot'],T=chosen['path']['T'],detour=chosen['path']['detour'],cost=chosen['cost']))

def choose(sc,t,belief,known,p,road,only=None):
    """Joint replacement and task-progress search over explicit contracts.

    Retiming is an established reference-governor idea. This implementation is
    a research prototype, not a claim that retiming itself is novel.
    All modes use the same routes, plants, constraints and deadline accounting.
    """
    begin=time.perf_counter()
    if sc.get('method')=='radio_only':
        s,ids=observed_state(belief,t)
        if 5 not in ids:return None,dict(time=t,records=[],cpu=time.perf_counter()-begin,chosen=None)
        choices=[]
        for k in sc['candidate_ids']:
            if k not in ids:continue
            anchors=sorted([j for j in range(5) if j in ids and np.linalg.norm(s[k,:2]-s[j,:2])<sc['settings']['radio_range']],key=lambda j:np.linalg.norm(s[k,:2]-s[j,:2]))[:3]
            if len(anchors)<3:continue
            side=1 if s[k,1]>=0 else -1;slot=[-24. if side>0 else -16.,side*9.]
            launch=t+sc['planning_budget'];T=8.
            velocity=s[k,3]*np.array([np.cos(s[k,2]),np.sin(s[k,2])])
            endpos,endvel=reference(sc,launch+T)
            path=quintic(launch,T,s[k,:2]+velocity*sc['planning_budget'],velocity,endpos+slot,endvel);path['detour']=0.
            choices.append(dict(candidate=k,anchors=anchors,slot=slot,path=path,progress_profile=None,
                                known_at_selection=sorted(known),accepted=True,reasons=[],
                                cost=float(np.linalg.norm(s[k,:2]-s[5,:2])),
                                predicted_release=None,rule='radio-only nearest, three in-range anchors, common 8 s approach reference'))
        proposal=min(choices,key=lambda q:q['cost']) if choices else None
        return proposal,dict(time=t,records=choices,known=sorted(known),cpu=time.perf_counter()-begin,
                             chosen=None if proposal is None else {key:proposal[key] for key in ['candidate','anchors','slot','cost']})
    # The published OMRS controller has no deadline/pool-selection rule. Its
    # task adapter borrows the SAME physical approach selector without forcing
    # an extra sequential four-second delay into its candidate screen.
    selector_sc=dict(sc,method='guarded') if sc.get('method','').startswith('omrs_') else sc
    proposal,decision=choose_nominal(selector_sc,t,belief,known,p,road,only)
    merged=decision['records'];chosen=[]
    for row in merged:
        profile=row.get('progress_profile')
        if row.get('accepted'):
            loss=0. if profile is None else sc['speed']*(1-profile['scale'])*(profile['duration']-2.)
            row['progress_loss_m']=loss;row['cost']+=.35*loss;chosen.append(row)
    proposal=min(chosen,key=lambda q:q['cost']) if chosen else None
    if sc.get('method')=='guarded' and sc.get('refine_forecast',True) and proposal is not None:
        observed,_=observed_state(belief,t);proposal=None
        for q in sorted(chosen,key=lambda row:row['cost'])[:3]:
            if time.perf_counter()-begin>=sc['planning_budget']-.8:break
            verified=predictor(sc,t,observed,[q],p,road,known,dt=.1,certified=True)
            predicted=float(verified['release'][0]);q['coarse_predicted_release']=q['predicted_release']
            q['predicted_release']=predicted if predicted else None;q['certificate_forecast']=True
            if predicted and predicted+sc.get('nominal_deadline_margin',1.)<=sc['release_deadline']:
                proposal=q;break
            q['accepted']=False;q['reasons'].append('certificate_forecast_deadline')
    return proposal,dict(time=t,records=merged,known=sorted(known),cpu=time.perf_counter()-begin,
                         original_route_count=decision.get('original_route_count',0),
                         searched_route_count=decision.get('searched_route_count',0),
                         chosen=None if proposal is None else {key:proposal[key] for key in ['candidate','anchors','slot','cost','progress_profile','predicted_release']})

def route_changed(plan,t,known,road,p):
    new=set(known)-set(plan['known_at_selection'])
    if not new:return False
    for tt in np.linspace(max(t,plan['path']['t0']),plan['path']['t0']+plan['path']['T'],40):
        pos,vel=eval_path(plan['path'],tt);center=pos+p.wheelbase/2*vel/max(np.linalg.norm(vel),1e-9)
        if road.hazard_gap(center,new,body_radius=np.hypot(p.length/2,p.width/2))<.25:return True
    return False

def exit_admissible(sc,t,state,belief,known,p,road):
    path=exit_reference(sc,t,state);s=state[None].copy();min_gap=1e6
    desc=dict(road.description);desc['hazards']=[h for h in road.hazards if h['id'] in known];nominal=Road(desc)
    for kk in range(91):
        now=t+.2*kk;des=trajectory_velocity(s[0],path,now,p)
        u=commands(s,des[None],p,nominal);others=[extrapolate(q,now) for j,q in belief.items() if j!=5]
        # Long-range forecast uses announced lane + current longitudinal motion;
        # no hidden future random speed phase is accessed.
        center=s[0,:2]+p.wheelbase/2*np.array([np.cos(s[0,2]),np.sin(s[0,2])])
        for other in others:
            oc=other[:2]+p.wheelbase/2*np.array([np.cos(other[2]),np.sin(other[2])])
            min_gap=min(min_gap,np.linalg.norm(center-oc)-2*np.hypot(p.length/2,p.width/2))
        hgap=nominal.hazard_gap(center,known,body_radius=np.hypot(p.length/2,p.width/2))
        if hgap<.25:return False,dict(reason='exit_hazard',gap=float(hgap))
        if kk<90:s=step(s,u,.2,p,nominal)
    return min_gap>=.55,dict(reason='exit_clearance',gap=float(min_gap))

def transfer_rate(sc,t,alpha,plan,belief,fresh_mask,p,road,known):
    """Short-horizon forward admissibility filter on a scalar transfer rate.

    Old support remains until the measured new branch is ready. If no positive
    rate passes, keep alpha; do not label the fallback as certified progress.
    """
    s,ids=observed_state(belief,t);k=plan['candidate'];ref,feed=reference(sc,t)
    error=np.linalg.norm(s[k,:2]-(ref+plan['slot']))
    velocity=s[k,3]*np.array([np.cos(s[k,2]),np.sin(s[k,2])])
    if sc.get('method') in ['overlap','cooperative','guarded','geometry_only']:
        if any(j not in ids for j in plan['anchors']):return 0.,dict(reason='missing_anchor_state')
        # Nominal causal geometry is used online. The separate bounded-error
        # certificate is assessed offline; no assumed radius is hidden here.
        radii=0.
        if sc.get('method')=='guarded':
            horizon=sc['settings']['control_dt']
            radii=np.zeros(len(s))
            cert_nodes=sorted(set([0,1,2,3,4,5,k]))
            for j in cert_nodes:
                if j not in belief:continue
                packet=belief[j]
                if sc.get('enclosure','assumed_jerk')=='local_model':
                    if sc.get('elevation_information')!='surveyed_height_field':raise ValueError('Local model requires explicit public elevation map')
                    radii[j]=cached_local_ball(packet,t,horizon,p,road,feed)
                elif sc.get('enclosure')=='global_model':
                    radii[j]=global_ball(packet,t,horizon,p,road.description,feed)
                else:
                    radii[j]=packet_ball(packet,t,horizon,sc.get('ground_acceleration_bound',5.),jerk_bound=sc.get('ground_jerk_bound',12.))
                    age=max(0.,t-packet['time']);acc=np.asarray(packet.get('ground_acceleration',[0.,0.]))
                    vel=packet.get('ground_velocity',s[j,3]*np.array([np.cos(s[j,2]),np.sin(s[j,2])]))+age*acc
                    radii[j]+=np.linalg.norm(vel-feed)*horizon+.5*np.linalg.norm(acc)*horizon*horizon
        interval=(tuned_interval(s[:,:2],plan,alpha,radii,fresh_mask,sc['support_floor']+.002)
            if sc.get('method')=='guarded' else admissible_interval(s[:,:2],plan,alpha,radii,fresh_mask,sc['support_floor']+.002))
        upper=interval['upper'] if interval['feasible'] else alpha
        ready=error<=sc['position_tolerance'] and np.linalg.norm(velocity-feed)<=sc['velocity_tolerance']
        if not ready:upper=min(upper,.95)
        rate=min(sc['transfer_max_rate'],max(0.,upper-alpha)/sc['settings']['control_dt'])
        window=conditional_progress_window(alpha,sc['release_deadline'],t,sc['settings']['packet_delay'],sc['settings']['control_dt'],upper,sc['transfer_max_rate'])
        cert_nodes=sorted(set([0,1,2,3,4,5,k]))
        return rate,dict(reason='support_interval',interval=interval,readiness=bool(ready),window=window,
            radii=np.broadcast_to(radii,(len(s),)).tolist(),certificate_nodes=cert_nodes,
            centers=s[cert_nodes,:2].tolist(),leased_edges=np.argwhere(np.triu(fresh_mask,1)).tolist(),
            packet_times={str(j):float(belief[j]['time']) for j in cert_nodes if j in belief})
    if error>sc['position_tolerance'] or np.linalg.norm(velocity-feed)>sc['velocity_tolerance']:
        return 0.,dict(reason='candidate_readiness',error=float(error))
    # Geometric support uses the SAME effective edge mask as execution.
    rates=[.25,.15,.08,.04,0.];logs=[]
    for rate in rates:
        a=min(1.,alpha+rate*.5);w,offset=graph(plan,a)
        # Candidate activation must already have fresh received information.
        if any(j not in ids for j in plan['anchors']):continue
        w*=fresh_mask;mu=support(s[:,:2],w,plan)
        desired=np.zeros((len(s),2))
        for i in range(len(s)):
            if i in [0,1]:desired[i]=path_velocity(s[i],ref+OFFSETS[i],feed)
            elif w[i].sum()>1e-9:desired[i]=feedback(i,s[i],{j:s[j] for j in ids},w,offset,feed,sc['formation_gain'])[0]
            else:desired[i]=s[i,3]*np.array([np.cos(s[i,2]),np.sin(s[i,2])])
        request=commands(s,desired,p,road,known);request,_=safety_batch(s,request,p,road,known)
        predicted=step(s,request,.1,p,road,known)
        _,q=quantities(predicted,request,p,road,known)
        after=support(predicted[:,:2],w,plan)
        good=mu>=sc['support_floor'] and after>=sc['support_floor'] and np.max(q['lateral'])<p.lateral_max and np.max(q['friction'])<1
        logs.append(dict(rate=rate,support=mu,next_support=after,accepted=bool(good)))
        if good:return rate,dict(reason='forward_filter',trials=logs)
    return 0.,dict(reason='no_admissible_rate',trials=logs)
