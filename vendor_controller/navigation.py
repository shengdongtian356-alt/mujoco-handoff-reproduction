"""Causal service-route navigation for the height-field Ackermann fleet.

This deliberately is not a new autonomous-driving research contribution.  It is
an explicit, shared motion-planning layer so that admission compares moving
agents which can actually bypass obstacles, rather than permanently braked
points.  Only hazard IDs delivered by perception/radio enter the route.
"""
from __future__ import annotations
import numpy as np
from functools import lru_cache
from plant.physics import wrap


def _lanes(sc, n):
    initial=np.asarray(sc['initial'],float)
    lanes=initial[:n,1].copy()
    lanes[6:]=np.asarray(sc['free_targets'],float)[:max(0,n-6)]
    return lanes


def _obstacles(road, known):
    """Do not read coordinates/type of a hazard whose ID has not been sensed."""
    known=set(known)
    return [h for h in road.hazards if h['id'] in known]


@lru_cache(maxsize=128)
def _compiled_clusters(hazards,body):
    """Connected inflated disks; map compilation is shared by all rollouts.

    Nearby hazards whose forbidden lateral intervals overlap must be bypassed
    together.  Looking at the original lane separately for each disk would
    drive a pit detour into an adjacent rock which did not block that lane.
    """
    rows=[dict(id=h[0],x=h[1],y=h[2],r=h[3],low=h[2]-h[3]-body-.85,high=h[2]+h[3]+body+.85) for h in hazards]
    pending=set(range(len(rows)));clusters=[]
    while pending:
        connected={pending.pop()};changed=True
        while changed:
            changed=False
            for j in list(pending):
                if any(abs(rows[j]['x']-rows[k]['x'])<=18+rows[j]['r']+rows[k]['r'] and max(rows[j]['low'],rows[k]['low'])<=min(rows[j]['high'],rows[k]['high'])+1.6 for k in connected):
                    connected.add(j);pending.remove(j);changed=True
        items=[rows[k] for k in connected]
        clusters.append(dict(ids=tuple(sorted(h['id'] for h in items)),xmin=min(h['x'] for h in items),xmax=max(h['x'] for h in items),low=min(h['low'] for h in items),high=max(h['high'] for h in items)))
    return tuple(sorted(clusters,key=lambda c:c['xmin']))


def known_clusters(known,p,road):
    hazards=tuple(sorted((int(h['id']),float(h['x']),float(h['y']),float(h['radius'])) for h in _obstacles(road,known)))
    return _compiled_clusters(hazards,float(np.hypot(p.length/2,p.width/2)))


def relevant_hazards(lane,known,p,road):
    return {identifier for cluster in known_clusters(known,p,road) if cluster['low']-.35<lane<cluster['high']+.35 for identifier in cluster['ids']}


def spatial_route(sc, x, lanes, known, p, road):
    """Announced spatial lane route, returning y, dy/dx, and d2y/dx2.

    Known disk clusters are inflated by body radius and tracking margin. Gaussian
    detours give a C-infinity road reference with bounded curvature; choosing
    the inward side keeps these service lanes inside the paved apron.  The
    reference uses no current/hidden traffic future and is shared with prediction.
    """
    x=np.asarray(x,float);lanes=np.broadcast_to(np.asarray(lanes,float),x.shape)
    y=lanes.copy();dy=np.zeros_like(x);ddy=np.zeros_like(x)
    body=float(np.hypot(p.length/2,p.width/2))
    road_min=float(sc['settings']['road_ymin'])+body+.35
    road_max=float(sc['settings']['road_ymax'])-body-.35
    for cluster in known_clusters(known,p,road):
        affected=(lanes>cluster['low']-.35)&(lanes<cluster['high']+.35)
        lower=cluster['low']-.8;upper=cluster['high']+.8
        dl=abs(lanes-lower);du=abs(lanes-upper)
        dl=np.where(lower>=road_min,dl,1e6);du=np.where(upper<=road_max,du,1e6)
        # Nearest usable corridor; only ties prefer the road centre.
        choose_lower=(dl<du-1e-9)|((abs(dl-du)<1e-9)&(lanes>=0))
        target=np.where(choose_lower,lower,upper)
        # Neither-side-feasible is deliberately left for safety/mission failure,
        # rather than pretending this sparse-apron planner solved a blocked road.
        target=np.where((dl>=1e6)&(du>=1e6),lanes,target)
        amplitude=np.where(affected,target-lanes,0.)
        # Body centre is ahead of the rear axle; crest must arrive early.
        centre=(cluster['xmin']+cluster['xmax'])/2-p.wheelbase/2
        sigma=10.+(cluster['xmax']-cluster['xmin'])/2
        z=(x-centre)/sigma;g=np.exp(-.5*z*z)
        y+=amplitude*g
        dy+=-amplitude*g*z/sigma
        ddy+=amplitude*g*(z*z-1.)/(sigma*sigma)
    return y,dy,ddy


def route_desired(sc, states, t, known, p, road):
    """Fast vectorized public-route tracker for (..., N, 6) actual states.

    Returns virtual Cartesian velocities understood by commands().  Its yaw
    adapter requests exactly the pure-pursuit steering, so the normal steering
    actuator, front-wheel angle/rate, force and power constraints remain active.
    """
    state=np.asarray(states,float);n=state.shape[-2]
    lanes=_lanes(sc,n)
    lookahead=3.+.6*np.maximum(state[...,3],0.)
    target_x=state[...,0]+lookahead
    target_y,_,curvature_derivative=spatial_route(sc,target_x,lanes,known,p,road)
    _,dy,_=spatial_route(sc,state[...,0],lanes,known,p,road)
    vector=np.stack((target_x-state[...,0],target_y-state[...,1]),axis=-1)
    distance=np.maximum(np.linalg.norm(vector,axis=-1),1.)
    error=wrap(np.arctan2(vector[...,1],vector[...,0])-state[...,2])
    steering=np.arctan2(2*p.wheelbase*np.sin(error),distance)
    curvature=np.abs(curvature_derivative)/(1.+dy*dy)**1.5
    # Predictor receives nominal task cruise, not the hidden individual phase.
    desired_speed=np.full(state.shape[:-1],float(sc['speed']))
    lateral_cap=np.sqrt(.65*p.lateral_max/np.maximum(curvature,1e-5))
    desired_speed=np.minimum(desired_speed,lateral_cap)
    # Slow large initial heading errors without commanding reverse gear.
    desired_speed*=np.maximum(.35,np.cos(np.minimum(np.abs(error),np.pi/2)))
    yaw=state[...,2]+np.maximum(state[...,3],.3)*np.tan(steering)/(p.wheelbase*1.65)
    return desired_speed[...,None]*np.stack((np.cos(yaw),np.sin(yaw)),axis=-1)


class FleetNavigator:
    """Perception-triggered event logger around the shared vectorized tracker."""
    def __init__(self,sc,p,road):
        self.sc,self.p,self.road=sc,p,road
        self.known=[set() for _ in sc['initial']]
        self.events=[]
        self._passed=set()
        self._entered=set()

    def velocity(self,i,state,t,known,neighbors=None):
        known=set(known);new=known-self.known[i]
        lane=_lanes(self.sc,len(self.known))[i]
        relevant=relevant_hazards(lane,self.known[i]|known,self.p,self.road)
        for h in _obstacles(self.road,new):
            if state[0]<h['x'] and h['id'] in relevant:
                self._entered.add((i,h['id']))
                self.events.append(dict(time=float(t),vehicle=int(i),kind='route_replanned',hazard=int(h['id']),reason='causal hazard report',remaining=float(h['x']-state[0])))
        self.known[i]|=known
        for h in _obstacles(self.road,self.known[i]):
            key=(i,h['id'])
            if key in self._entered and key not in self._passed and state[0]>h['x']+h['radius']+self.p.length:
                self._passed.add(key)
                self.events.append(dict(time=float(t),vehicle=int(i),kind='obstacle_passed',hazard=int(h['id'])))
        full=np.asarray(self.sc['initial'],float).copy();full[i]=state
        desired=route_desired(self.sc,full,t,self.known[i],self.p,self.road)[i]
        if i>=6:
            phase=float(self.sc.get('free_phases',[0.]*max(0,len(self.known)-6))[i-6])
            hidden_cruise=self.sc['speed']+.065*np.sin(.15*float(t)+phase)
            desired*=hidden_cruise/self.sc['speed']
        return desired

    def paths(self,known=None,xmin=None,xmax=None,samples=101):
        """JSON-safe plotted announced routes, never the hidden road map."""
        initial=np.asarray(self.sc['initial'],float)
        xmin=float(np.min(initial[:,0])-3 if xmin is None else xmin)
        xmax=float(np.max(initial[:,0])+self.sc['speed']*self.sc['settings']['duration']+20 if xmax is None else xmax)
        x=np.linspace(xmin,xmax,samples)
        result=[]
        for i,lane in enumerate(_lanes(self.sc,len(initial))):
            ids=self.known[i] if known is None else set(known)
            y,_,_=spatial_route(self.sc,x,np.full_like(x,lane),ids,self.p,self.road)
            result.append(dict(vehicle=i,goal=[xmax,float(lane)],known=sorted(ids),points=np.c_[x,y].tolist()))
        return result

    def serialization(self):
        return dict(kind='causal_announced_service_routes',events=list(self.events),paths=self.paths(),known=[sorted(x) for x in self.known])


def curved_safety(states,request,p,road,known,neighbors=None,clearance=.4):
    """Short-horizon curved stopping-corridor supervisor (not a proof).

    Avoids the zero-speed deadlock of braking whenever a disk lies anywhere in
    a straight forward ray.  A steering action may proceed only if its sampled
    curved stopping corridor remains clear.  Uses present detected obstacles
    and delivered neighbour states, no future ground truth.  Returns commands
    and integer hazard/traffic flags.  Both execution and prediction must call
    this same guard if it replaces the legacy straight-ray guard.
    """
    state=np.asarray(states,float);single=state.ndim==1
    if single:state=state[None]
    control=np.asarray(request,float).copy()
    if single:control=control[None]
    flat=state.reshape((-1,6));u=control.reshape((-1,2));n=len(flat)
    v=np.maximum(flat[:,3],0)
    # Conservative actuator settling and brake distance, with a small crawl
    # check so a stopped vehicle cannot accelerate into the nearest obstacle.
    distance=np.maximum(.65,v*.65+v*v/(2*p.brake/p.mass))
    grid=np.linspace(0,1,13)
    along=distance[:,None]*grid
    # Assume steering can be anywhere between actual and requested angle.
    requested=np.clip(u[:,1],-p.steer_max,p.steer_max)
    curvature=np.tan(.65*requested+.35*flat[:,4])/p.wheelbase
    angle=curvature[:,None]*along
    co=np.cos(flat[:,2])[:,None];si=np.sin(flat[:,2])[:,None]
    sx=np.where(abs(curvature[:,None])>1e-6,np.sin(angle)/np.where(abs(curvature[:,None])>1e-6,curvature[:,None],1),along)
    sy=np.where(abs(curvature[:,None])>1e-6,(1-np.cos(angle))/np.where(abs(curvature[:,None])>1e-6,curvature[:,None],1),0.)
    x=flat[:,0,None]+co*sx-si*sy;y=flat[:,1,None]+si*sx+co*sy
    yaw=flat[:,2,None]+angle
    cx=x+p.wheelbase/2*np.cos(yaw);cy=y+p.wheelbase/2*np.sin(yaw)
    flags=np.zeros(n,int)
    for h in _obstacles(road,known):
        dx=float(h['x'])-cx;dy=float(h['y'])-cy
        front=dx*np.cos(yaw)+dy*np.sin(yaw);side=-dx*np.sin(yaw)+dy*np.cos(yaw)
        gap=np.hypot(np.maximum(abs(front)-p.length/2,0),np.maximum(abs(side)-p.width/2,0))-float(h['radius'])
        hit=np.min(gap,axis=-1)<clearance
        flags|=hit.astype(int)
    if neighbors is not None:
        other=np.asarray(neighbors,float)
        if other.shape==state.shape:
            count=state.shape[-2]
            other=np.broadcast_to(other[...,None,:,:],state.shape[:-1]+(count,6)).reshape((n,count,6))
        elif other.ndim==2:other=np.broadcast_to(other,(n,)+other.shape)
        else:other=other.reshape((n,other.shape[-2],6))
        # Neighbour body discs deliberately conservative for moving traffic.
        other_heading=np.stack((np.cos(other[...,2]),np.sin(other[...,2])),axis=-1)
        centers=other[...,:2]+p.wheelbase/2*other_heading
        d=np.hypot(cx[:,None,:]-centers[:,:,0,None],cy[:,None,:]-centers[:,:,1,None])
        selfsame=np.linalg.norm(other[...,:2]-flat[:,None,:2],axis=-1)<1e-8
        hit=(np.min(d,axis=2)<2*np.hypot(p.length/2,p.width/2)+clearance)&~selfsame
        flags|=2*np.any(hit,axis=1).astype(int)
    u[flags>0,0]=-1.
    out=u.reshape(control.shape);flags=flags.reshape(state.shape[:-1])
    return (out[0],int(flags[0])) if single else (out,flags)
