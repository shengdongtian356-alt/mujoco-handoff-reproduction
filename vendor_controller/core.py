"""Shared plant, causal radio, road perception, and bearing feedback graph.

The height-field Ackermann plant is vendored, with provenance in MODEL.md.
No follower in the formation controller receives a desired absolute position.
"""
from pathlib import Path
import json, hashlib
from dataclasses import asdict, replace
import numpy as np
from plant.config import Vehicle, Settings
from plant.physics import step, commands, quantities, local_safety, wrap, rectangle_gap
from plant.terrain import Road
from plant.sensors import Network, extrapolate
from navigation import curved_safety
from progress import progress

ROOT=Path(__file__).resolve().parent
VEHICLE_COUNT=12
def set_size(n):
    global VEHICLE_COUNT
    VEHICLE_COUNT=int(n)
    if VEHICLE_COUNT<8:raise ValueError("At least six team vehicles and two external vehicles")
VEHICLE_COUNT=12
def set_size(n):
    global VEHICLE_COUNT
    VEHICLE_COUNT=int(n)
    if VEHICLE_COUNT<8:raise ValueError("At least six team vehicles and two external vehicles")
OFFSETS=np.array([[0,-3],[0,3],[-8,-3],[-8,3],[-16,-3],[-16,3]],float)
BASE=[(0,1),(0,2),(0,3),(1,2),(1,3),(2,3),(2,4)]
OLD=[(2,5),(3,5),(4,5)]
ANCHORS=[(2,4),(3,4),(2,3,4),(0,2,4),(0,3,4),(1,2,4),(1,3,4)]

def save(path,obj):
    def cv(x):
        if isinstance(x,np.ndarray):return x.tolist()
        if isinstance(x,np.generic):return x.item()
        raise TypeError(type(x).__name__)
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=cv,allow_nan=False),encoding='utf8')

def digest(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def scenario(seed=101,family='nominal'):
    rng=np.random.default_rng(seed)
    speed=float(rng.uniform(.8,1.05))
    mass=float(rng.uniform(1100,1500));power=float(rng.uniform(2600,3400))
    if family=='heavy':mass=float(rng.uniform(1800,2300));power=float(rng.uniform(1900,2500))
    p=replace(Vehicle(),mass=mass,power=power)
    cfg=replace(Settings(),duration=65.,dt=.05,control_dt=.1,sensing_dt=.2,packet_delay=.2,
                packet_ttl=1.2,radio_range=38.,camera_range=27.,camera_halfangle=np.deg2rad(50),
                road_ymin=-27,road_ymax=27,clearance=.35)
    if family=='network':cfg=replace(cfg,packet_delay=.4,packet_ttl=1.4,radio_range=30.)
    s=np.zeros((12,6));s[:6,:2]=OFFSETS+[45,0]
    s[6:,:2]=np.array([[18,15],[26,21],[24,-15],[33,-21],[44,15],[49,-15]])
    s[6:,:2]+=rng.uniform(-.6,.6,(6,2))
    s[6:10,0]+=rng.uniform(-4.,4.,4)
    s[:,3]=speed;s[6:10,3]=rng.uniform(.7,1.05,4)
    s[6:10,2]=rng.uniform(-.12,.12,4);s[9,2]=rng.uniform(.35,.55)
    s[:,5]=(p.rolling*p.mass*9.81+p.drag*s[:,3]**2)/p.force
    hazards=[dict(id=0,kind='pothole',x=31.,y=15.,radius=1.2,height=-.35),
             dict(id=1,kind='rock',x=40.,y=-15.,radius=1.,height=.9)]
    if family=='obstacle':hazards.append(dict(id=2,kind='rock',x=38.,y=10.,radius=1.4,height=1.3))
    if family=='impossible':
        # A predeclared rejection case: all candidates outside a time-reachable region.
        s[6:10,0]-=45;cfg=replace(cfg,radio_range=85.)
    if family=='maneuver':
        # A nearby north vehicle is already ahead of its rear support slot.
        # The task forbids reverse gear but does not prevent a forward U-turn.
        # This tests current pose/route, not merely Euclidean radio distance.
        s[6,:2]=[39.+rng.uniform(-.6,.6),12.+rng.uniform(-.4,.4)]
        s[6,2]=0.;s[6,3]=speed
    hill=float(rng.uniform(.65,1.05)) if family!='heavy' else float(rng.uniform(1.2,1.65))
    deadline=float(rng.uniform(31,37)) if family!='deadline' else float(rng.uniform(24,28))
    if family=='impossible':deadline=14.
    if family=='maneuver':deadline=float(rng.uniform(20.,24.))
    return dict(schema=2,seed=seed,family=family,mission_units=6,vehicle=asdict(p),settings=asdict(cfg),initial=s.tolist(),
                speed=speed,request_time=2.,release_deadline=deadline,formation_gain=.45,
                position_tolerance=.75,velocity_tolerance=.28,ready_hold=1.5,post_hold=8.,
                support_floor=.012,transfer_max_rate=.25,planning_budget=4.,nominal_deadline_margin=.5,exit_advance=8.,
                terrain=dict(enabled=True,hill_height=hill,hill_x=64.,hill_y=0.,hill_sx=22.,hill_sy=22.,hazards=hazards),
                candidate_ids=[6,7,8,9],leaver=5,leaders=[0,1],retained=[2,3,4],
                free_targets=s[6:,1].tolist(),free_phases=rng.uniform(0,2*np.pi,6).tolist(),
                disturbance=float(rng.uniform(.004,.012)),loss=.02)

def road_detect(s,p,cfg,road):
    """Vectorized ideal cone + terrain/vehicle occlusion, NOT image recognition."""
    n=len(s);pose=road.pose(s,p);pos=np.c_[s[:,:2],pose['z']]
    camera=pos+cfg.camera_height*pose['up']
    axis=np.cos(cfg.camera_pitch)*pose['forward']+np.sin(cfg.camera_pitch)*pose['up']
    if not road.hazards:return [set() for _ in range(n)],camera,axis
    target=np.array([[h['x'],h['y'],float(road.height(h['x'],h['y'],set()))+max(.12,h['height'])] for h in road.hazards])
    d=target[None]-camera[:,None];distance=np.linalg.norm(d,axis=-1)
    ok=(distance>.3)&(distance<cfg.camera_range)&(np.einsum('nhd,nd->nh',d,axis)/np.maximum(distance,1e-9)>np.cos(cfg.camera_halfangle))
    frac=np.linspace(.06,.94,18);q=camera[:,None,None]+d[:,:,None]*frac[None,None,:,None]
    ok&=np.all(q[...,2]>road.height(q[...,0],q[...,1])+.04,axis=-1)
    for target_index,h in enumerate(road.hazards):
        if h['kind']=='rock':
            inside=np.linalg.norm(q[...,:2]-[h['x'],h['y']],axis=-1)<h['radius']
            blocked=np.any(inside&(q[...,2]<road.height(h['x'],h['y'])+h['height']),axis=-1)
            # A rock can occlude a different target, not its own visible surface.
            # This is geometric object detection, not visibility of its top-centre point.
            blocked[:,target_index]=False
            ok&=~blocked
    center=pos+pose['forward']*(p.wheelbase/2)
    for j in range(n):
        a=center[j,:2]-camera[:,:2]
        fraction=np.clip(np.einsum('nd,nhd->nh',a,d[...,:2])/np.maximum(np.sum(d[...,:2]**2,axis=-1),1e-9),0,1)
        ray=camera[:,None]+fraction[...,None]*d
        blocked=(fraction>.02)&(fraction<.98)&(np.linalg.norm(ray[...,:2]-center[j,:2],axis=-1)<p.width/2)&(ray[...,2]>pos[j,2]-.1)&(ray[...,2]<pos[j,2]+1.35)
        blocked[j]=False;ok&=~blocked
    return [{road.hazards[j]['id'] for j in np.flatnonzero(ok[i])} for i in range(n)],camera,axis

def graph(plan,alpha):
    w=np.zeros((VEHICLE_COUNT,VEHICLE_COUNT));offsets=np.zeros((VEHICLE_COUNT,2));offsets[:6]=OFFSETS
    for i,j in BASE:w[i,j]=w[j,i]=1.
    for i,j in OLD:w[i,j]=w[j,i]=1-alpha
    if plan is not None:
        k=plan['candidate'];offsets[k]=plan['slot']
        for j in plan['anchors']:w[k,j]=w[j,k]=alpha
    # A certificate-local plan can explicitly restrict its guaranteed edges.
    # Executed controller plans never carry this key.
    if plan is not None and 'edge_mask' in plan:w*=np.asarray(plan['edge_mask'],float)
    return w,offsets

def bearing_matrix(x,w):
    n=len(x);B=np.zeros((2*n,2*n))
    for i,j in zip(*np.where(np.triu(w,1)>1e-12)):
        d=x[j]-x[i];g=d/max(np.linalg.norm(d),1e-12);P=w[i,j]*(np.eye(2)-np.outer(g,g))
        a=slice(2*i,2*i+2);b=slice(2*j,2*j+2)
        B[a,a]+=P;B[b,b]+=P;B[a,b]-=P;B[b,a]-=P
    return B

def reduced_support(x,w,plan=None):
    """Eliminate optional branch nodes, retaining actual core followers 2,3,4."""
    B=bearing_matrix(x,w);r=np.array([4,5,6,7,8,9]);optional=[]
    for j in [5]+([] if plan is None else [plan['candidate']]):
        if w[j].sum()>1e-10:optional.extend([2*j,2*j+1])
    S=B[np.ix_(r,r)]
    if optional:
        C=B[np.ix_(r,optional)];A=B[np.ix_(optional,optional)]
        S=S-C@np.linalg.pinv(A,rcond=1e-10)@C.T
    return (S+S.T)/2

def support(x,w,plan=None):return max(0.,float(np.linalg.eigvalsh(reduced_support(x,w,plan))[0]))

def quintic(t0,T,start,velocity,end,final_velocity):
    """C2 approach reference; acceleration endpoints set to zero."""
    start,velocity,end,final_velocity=map(lambda x:np.asarray(x,dtype=float),[start,velocity,end,final_velocity])
    c=np.zeros((6,2));c[0]=start;c[1]=velocity
    M=np.array([[T**3,T**4,T**5],[3*T**2,4*T**3,5*T**4],[6*T,12*T**2,20*T**3]])
    c[3:]=np.linalg.solve(M,np.array([end-start-velocity*T,final_velocity-velocity,np.zeros(2)]))
    return dict(t0=float(t0),T=float(T),coeff=c.tolist())

def eval_path(path,t):
    u=np.clip(t-path['t0'],0,path['T']);c=np.array(path['coeff']);powers=u**np.arange(6)
    pos=powers@c;vel=(np.arange(1,6)*u**np.arange(5))@c[1:]
    if t>path['t0']+path['T']:pos+=(t-path['t0']-path['T'])*vel
    r=np.clip((t-path['t0'])/path['T'],0,1);amp=path.get('detour',0.)
    pos[1]+=amp*64*r**3*(1-r)**3
    vel[1]+=amp*192*r**2*(1-r)**2*(1-2*r)/path['T']
    return pos,vel

def path_velocity(s,pos,vel,gain=.8):
    desired=vel+gain*(pos-s[...,:2]);norm=np.linalg.norm(desired,axis=-1,keepdims=True)
    return desired*np.minimum(1,2.6/np.maximum(norm,1e-9))

def trajectory_velocity(state,path,t,p):
    """Pure pursuit curvature and tangential speed tracking for approach/exit.

    The virtual yaw adapter makes commands() request exactly the pure-pursuit
    steering angle; it does not bypass steering/power/effort plant constraints.
    """
    position,velocity=eval_path(path,t);speed=np.linalg.norm(velocity)
    tangent=velocity/max(speed,1e-9)
    target_speed=float(np.clip(speed+.6*np.dot(position-state[:2],tangent),.05,2.6))
    lookahead=3.+.6*state[3]
    target,_=eval_path(path,t+min(9.,lookahead/max(speed,.4)))
    vector=target-state[:2];distance=max(np.linalg.norm(vector),1.)
    error=wrap(np.arctan2(vector[1],vector[0])-state[2])
    steering=np.arctan2(2*p.wheelbase*np.sin(error),distance)
    yaw=state[2]+max(state[3],.3)*np.tan(steering)/(p.wheelbase*1.65)
    return target_speed*np.array([np.cos(yaw),np.sin(yaw)])

def trajectory_velocity_batch(state,coeff,t0,T,detour,t,p):
    """Identical pure pursuit for a batch of candidate/exit routes."""
    def evaluate(tt):
        tt=np.broadcast_to(tt,t0.shape);u=np.clip(tt-t0,0,T)
        pos=np.einsum('bi,bid->bd',u[:,None]**np.arange(6),coeff)
        vel=np.einsum('bi,bid->bd',np.arange(1,6)*(u[:,None]**np.arange(5)),coeff[:,1:])
        pos+=np.maximum(tt-t0-T,0)[:,None]*vel
        r=np.clip((tt-t0)/T,0,1)
        pos[:,1]+=detour*64*r**3*(1-r)**3
        vel[:,1]+=detour*192*r**2*(1-r)**2*(1-2*r)/T
        return pos,vel
    pos,vel=evaluate(t);speed=np.linalg.norm(vel,axis=1);tangent=vel/np.maximum(speed[:,None],1e-9)
    target_speed=np.clip(speed+.6*np.sum((pos-state[:,:2])*tangent,axis=1),.05,2.6)
    preview=np.minimum(9.,(3.+.6*state[:,3])/np.maximum(speed,.4));target,_=evaluate(t+preview)
    vector=target-state[:,:2];distance=np.maximum(np.linalg.norm(vector,axis=1),1.)
    error=wrap(np.arctan2(vector[:,1],vector[:,0])-state[:,2])
    steering=np.arctan2(2*p.wheelbase*np.sin(error),distance)
    yaw=state[:,2]+np.maximum(state[:,3],.3)*np.tan(steering)/(p.wheelbase*1.65)
    return target_speed[:,None]*np.c_[np.cos(yaw),np.sin(yaw)]

def reference(sc,t):return progress(sc,t)

def free_velocity(sc,s,t):
    desired=np.tile([sc['speed'],0.],(len(s),1));ref,v=reference(sc,t)
    for i in [0,1]:desired[i]=path_velocity(s[i],ref+OFFSETS[i],v)
    for i in range(6,len(s)):
        speed=sc['speed']+.065*np.sin(.15*t+sc['free_phases'][i-6])
        desired[i]=[speed,.45*(sc['free_targets'][i-6]-s[i,1])]
    return desired

def exit_reference(sc,t,state):
    velocity=state[3]*np.array([np.cos(state[2]),np.sin(state[2])])
    target=state[:2]+[sc['speed']*18+sc['exit_advance'],20.-state[1]]
    return quintic(t,18.,state[:2],velocity,target,np.array([sc['speed'],0.]))

def feedback(i,own,neighbors,weights,offsets,feed,gain):
    correction=np.zeros(2);used=[]
    for j in np.flatnonzero(weights[i]>1e-10):
        if j not in neighbors:continue
        d=offsets[j]-offsets[i];g=d/max(np.linalg.norm(d),1e-9);P=np.eye(2)-np.outer(g,g)
        correction+=weights[i,j]*(P@(own[:2]-neighbors[j][:2]));used.append(int(j))
    desired=feed-gain*correction/max(weights[i].sum(),1e-9)
    desired*=min(1,2.6/max(np.linalg.norm(desired),1e-9))
    return desired,used

def safety_batch(s,u,p,road,known):
    """Delivered-traffic braking plus sampled curved known-hazard corridor."""
    s=np.asarray(s);one=s.ndim==2
    if one:s=s[None];u=np.asarray(u)[None]
    u=u.copy();heading=np.stack((np.cos(s[...,2]),np.sin(s[...,2])),axis=-1)
    left=np.stack((-heading[...,1],heading[...,0]),axis=-1)
    stop=s[...,3]**2/(2*p.brake/p.mass)+s[...,3]*.55+p.wheelbase/2+np.hypot(p.length/2,p.width/2)+.45
    delta=s[:,None,:,:2]-s[:,:,None,:2]
    forward=np.einsum('bijd,bid->bij',delta,heading);side=abs(np.einsum('bijd,bid->bij',delta,left))
    closing=s[:,:,None,3]-s[:,None,:,3]*np.cos(s[:,:,None,2]-s[:,None,:,2])
    blocked=np.any((forward>0)&(forward<stop[...,None]+.3)&(side<p.width+.2)&((closing>.05)|(forward<p.length+.55)),axis=-1)
    flags=blocked.astype(int)*2
    u[...,0]=np.where(blocked,-1.,u[...,0])
    u,hazard_flags=curved_safety(s,u,p,road,known,neighbors=s,clearance=.4)
    flags|=hazard_flags
    return (u[0],flags[0]) if one else (u,flags)

def safety_one(state,request,neighbors,known,road,p):
    """The same separated traffic and hazard guards for a causal local observer."""
    u,traffic_flags=local_safety(state,request,neighbors,set(),road,p)
    u,hazard_flags=curved_safety(state,u,p,road,known,neighbors=neighbors if len(neighbors) else None,clearance=.4)
    return u,traffic_flags|hazard_flags

def model_signature():
    paths=[ROOT/x for x in ['core.py','algorithm.py','experiment.py','navigation.py','batch.py'] if (ROOT/x).exists()]+list((ROOT/'plant').glob('*.py'))
    return {p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}
