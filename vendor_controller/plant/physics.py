"""Vectorized low-speed Ackermann plant on a height field; no rigid-body contact solver."""
import numpy as np

def wrap(x):return (x+np.pi)%(2*np.pi)-np.pi
def wheel_angles(s,p):
    k=np.tan(s[...,4])/p.wheelbase
    return np.stack((np.arctan2(p.wheelbase*k,1-p.track*k/2),np.arctan2(p.wheelbase*k,1+p.track*k/2),np.zeros_like(k),np.zeros_like(k)),axis=-1)
def steer_jac(s,p):
    d=s[...,4];k=np.tan(d)/p.wheelbase
    return (1/np.cos(d)**2)[...,None]/np.stack(((1-p.track*k/2)**2+(p.wheelbase*k)**2,(1+p.track*k/2)**2+(p.wheelbase*k)**2),axis=-1)
def effort_flow(q,target,t,p):
    target=np.clip(target,-1,1);error=target-q;sg=np.sign(error);dist=abs(error);cap=p.effort_rate*p.effort_tau
    linear=np.maximum(0,(dist-cap)/p.effort_rate)
    return np.where(t<=linear,q+sg*p.effort_rate*t,target-sg*np.minimum(dist,cap)*np.exp(-np.maximum(t-linear,0)/p.effort_tau))
def quantities(s,u,p,road,known=None):
    s=np.atleast_2d(s);u=np.atleast_2d(u);v=np.maximum(s[:,3],0);d=s[:,4];q=s[:,5]
    grad=road.gradient(s[:,0],s[:,1],known);heading=np.column_stack((np.cos(s[:,2]),np.sin(s[:,2])))
    slope=(grad*heading).sum(axis=1);theta=np.arctan(slope);vh=v*np.cos(theta)
    envelope=np.minimum(p.force,p.power/np.maximum(v,1e-6));drive=np.maximum(q,0)*envelope;brake=np.maximum(-q,0)*p.brake
    rolling=p.rolling*p.mass*9.81*np.cos(theta)*np.tanh(v/.05)+p.drag*v*v
    gravity=p.mass*9.81*np.sin(theta)
    acceleration=(drive-brake-rolling-gravity)/p.mass
    acceleration=np.where((s[:,3]<=0)&(acceleration<0),0,acceleration)
    steering_rate=np.clip((np.clip(u[:,1],-p.steer_max,p.steer_max)-d)/p.steer_tau,-p.wheel_rate/steer_jac(s,p).max(axis=1),p.wheel_rate/steer_jac(s,p).max(axis=1))
    effrate=np.clip((np.clip(u[:,0],-1,1)-q)/p.effort_tau,-p.effort_rate,p.effort_rate)
    lateral=vh**2*np.tan(d)/p.wheelbase
    friction=np.hypot((drive-brake)/p.mass,lateral)/(p.friction*9.81*np.cos(theta))
    rhs=np.column_stack((vh*heading[:,0],vh*heading[:,1],vh*np.tan(d)/p.wheelbase,acceleration,steering_rate,effrate))
    return rhs,dict(drive=drive,brake=brake,resistance=rolling,grade_force=gravity,power=drive*v,brake_power=brake*v,
        grade_power=gravity*v,resistance_power=rolling*v,acceleration=acceleration,lateral=lateral,friction=friction,
        grade=theta,wheel_angles=wheel_angles(s,p),wheel_rates=np.column_stack((steer_jac(s,p)*steering_rate[:,None],np.zeros((len(s),2)))),effort_request_excess=np.maximum(abs(u[:,0])-1,0))
def rk(s,u,dt,p,road,known=None):
    dt=np.asarray(dt);interval=dt if dt.ndim==0 else dt[:,None]
    half=effort_flow(s[:,5],u[:,0],dt/2,p);end=effort_flow(s[:,5],u[:,0],dt,p)
    k1=quantities(s,u,p,road,known)[0];a=s+interval*k1/2;a[:,5]=half
    k2=quantities(a,u,p,road,known)[0];a=s+interval*k2/2;a[:,5]=half
    k3=quantities(a,u,p,road,known)[0];a=s+interval*k3;a[:,5]=end
    k4=quantities(a,u,p,road,known)[0];out=s+interval*(k1+2*k2+2*k3+k4)/6;out[:,5]=end
    return out
def step(s,u,dt,p,road,known=None):
    s=np.atleast_2d(s);u=np.atleast_2d(u);out=rk(s,u,dt,p,road,known)
    indices=np.flatnonzero(out[:,3]<0)
    if len(indices):
        # Resolve stopping, then a stationary brake/parking hold; no reverse gear.
        lo=np.zeros(len(indices));hi=np.full(len(indices),dt);stopping=s[indices];control=u[indices]
        for _ in range(22):
            mid=(lo+hi)/2
            positive=rk(stopping,control,mid,p,road,known)[:,3]>0
            lo=np.where(positive,mid,lo);hi=np.where(positive,hi,mid)
        hit=rk(stopping,control,lo,p,road,known);hit[:,3]=0
        out[indices]=rk(hit,control,dt-lo,p,road,known);out[indices,3]=np.maximum(0,out[indices,3])
    return out
def commands(s,desired_velocity,p,road,known=None):
    s=np.atleast_2d(s);desired_velocity=np.atleast_2d(desired_velocity)
    target_speed=np.minimum(np.linalg.norm(desired_velocity,axis=1),p.speed_max);target_yaw=np.arctan2(desired_velocity[:,1],desired_velocity[:,0])
    target_yaw=np.where(target_speed>.03,target_yaw,s[:,2])
    steer=np.arctan(p.wheelbase*1.65*wrap(target_yaw-s[:,2])/np.maximum(s[:,3],.3))
    zero=np.zeros((len(s),2));_,q=quantities(s,zero,p,road,known)
    # A shared actuator allocator protects lateral acceleration, including
    # the steering already present in the state. All comparison methods use it.
    current_curve=np.maximum(np.abs(np.tan(s[:,4])),1e-6)/p.wheelbase
    target_speed=np.minimum(target_speed,np.sqrt(.82*p.lateral_max/current_curve))
    upper_speed=s[:,3]+.15*np.maximum(0.,(p.force-q['resistance']-q['grade_force'])/p.mass)
    lateral_steer=np.arctan(p.wheelbase*.82*p.lateral_max/np.maximum(upper_speed**2,.01))
    steer=np.clip(steer,-np.minimum(p.steer_max,lateral_steer),np.minimum(p.steer_max,lateral_steer))
    slope=np.tan(q['grade']);surface_target=target_speed*np.sqrt(1+slope*slope)
    force=p.mass*1.25*(surface_target-s[:,3])+q['resistance']+q['grade_force']
    envelope=np.minimum(p.force,p.power/np.maximum(s[:,3],1e-6))
    effort=np.where(force>=0,force/envelope,force/p.brake)
    return np.column_stack((effort,steer))
def rectangle_gap(a,b,p):
    # OBB separating-axis gap: positive is a conservative lower bound to distance.
    yaw=np.array([a[2],b[2]]);e=np.column_stack((np.cos(yaw),np.sin(yaw)));left=np.column_stack((-np.sin(yaw),np.cos(yaw)))
    centers=np.array([a[:2],b[:2]])+e*(p.wheelbase/2)
    axes=np.vstack((e,left));delta=centers[1]-centers[0]
    radius=np.sum(abs(axes@e.T)*(p.length/2)+abs(axes@left.T)*(p.width/2),axis=1)
    return float(np.max(abs(axes@delta)-radius))
def min_clearance(s,p):
    result=1e6
    for i in range(len(s)):
        for j in range(i+1,len(s)):
            if np.linalg.norm(s[j,:2]-s[i,:2])>12:continue
            result=min(result,rectangle_gap(s[i],s[j],p))
    return result

def local_safety(state,request,neighbors,known,road,p):
    """Same reactive brake rule in prediction and execution; no future truth access."""
    command=np.array(request,copy=True);direction=np.array([np.cos(state[2]),np.sin(state[2])]);left=np.array([-direction[1],direction[0]])
    # Braking distance + actuator/command lag allowance + enclosing body front.
    body_radius=np.hypot(p.length/2,p.width/2)
    stop=state[3]**2/(2*(p.brake/p.mass))+state[3]*.55+p.wheelbase/2+body_radius+.45
    flags=0
    for h in road.hazards:
        if h['id'] not in known:continue
        r=np.array([h['x'],h['y']])-state[:2];forward=np.dot(r,direction);side=abs(np.dot(r,left))
        if 0<forward<stop+h['radius'] and side<h['radius']+p.width/2+.4:command[0]=-1.;flags|=1
    for other in neighbors:
        r=other[:2]-state[:2];ahead=np.dot(r,direction);side=abs(np.dot(r,left))
        if 0<ahead<stop+.3 and side<p.width+.2:
            relative=state[3]-other[3]*np.cos(other[2]-state[2])
            if relative>.05 or ahead<p.length+.55:command[0]=-1.;flags|=2
    return command,flags
