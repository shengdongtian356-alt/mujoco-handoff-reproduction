"""Separated visual perception, delayed radio state exchange, and shared hazard maps."""
import numpy as np
from .kinematics import ground_motion

def positions3(s,p,road):
    pose=road.pose(s,p);return np.column_stack((s[:,:2],pose['z'])),pose

def radio_positions(s,road):
    """Rear-reference radio antenna: surface point plus constant mast height.

    Its 3-D travel speed is exactly the surface speed v in this plant. This
    makes the range lease's travel bound a model consequence, not a drawing.
    """
    return np.c_[s[:,:2],road.height(s[:,0],s[:,1])+1.]

def camera_observations(s,p,cfg,road):
    pos,pose=positions3(s,p,road);camera=pos+cfg.camera_height*pose['up']
    axes=np.cos(cfg.camera_pitch)*pose['forward']+np.sin(cfg.camera_pitch)*pose['up']
    visible=np.zeros((len(s),len(s)),bool);detections=[set() for _ in s]
    def check(i,target,ignore=-1):
        delta=target-camera[i];distance=np.linalg.norm(delta)
        if distance<.3 or distance>cfg.camera_range or np.dot(delta,axes[i])/distance<np.cos(cfg.camera_halfangle):return False
        if not road.line_clear(camera[i],target):return False
        for j in range(len(s)):
            if j in [i,ignore]:continue
            center=pos[j]+pose['forward'][j]*p.wheelbase/2
            # Cylindrical occlusion proxy; explicitly separate from exact OBB collision evaluation.
            t=np.clip(np.dot(center[:2]-camera[i,:2],delta[:2])/max(np.dot(delta[:2],delta[:2]),1e-10),0,1)
            q=camera[i]+t*delta
            if .02<t<.98 and np.linalg.norm(q[:2]-center[:2])<p.width/2 and pos[j,2]-.1<q[2]<pos[j,2]+1.35:return False
        return True
    for i in range(len(s)):
        for j in range(len(s)):
            if i!=j:visible[i,j]=check(i,pos[j]+pose['up'][j]*1.15,j)
        for h in road.hazards:
            target=np.array([h['x'],h['y'],float(road.height(h['x'],h['y'],set()))+max(.12,h['height'])])
            if check(i,target):detections[i].add(h['id'])
    return visible,detections,camera,axes

class Network:
    def __init__(self,cfg,p,road,seed,loss=.02,n=12):
        self.n=int(n);self.cfg=cfg;self.p=p;self.road=road;self.inbox=[{} for _ in range(self.n)];self.known=[set() for _ in range(self.n)]
        self.queue=[];self.events=[];self.seed=seed;self.sent=0;self.delivered=0
        self.radio=np.zeros((self.n,self.n),bool)
        if not 0<=loss<=1:raise ValueError('Packet loss must lie in [0,1]')
        self.loss=loss
    def update(self,t,s,visual_detections):
        c=self.cfg;pos=radio_positions(s,self.road)
        self.radio=np.linalg.norm(pos[:,None]-pos[None,:],axis=-1)<=c.radio_range;np.fill_diagonal(self.radio,False)
        for i,found in enumerate(visual_detections):
            for hid in found-self.known[i]:self.events.append(dict(t=t,type='camera_detection',vehicle=i,hazard=hid))
            self.known[i]|=found
        pending=[]
        for arrival,i,j,packet in self.queue:
            if arrival>t+1e-8:pending.append((arrival,i,j,packet));continue
            if self.radio[i,j] and t-packet['time']<=c.packet_ttl:
                self.inbox[j][i]=packet;new=set(packet['known'])-self.known[j];self.known[j]|=set(packet['known']);self.delivered+=1
                for hid in new:self.events.append(dict(t=t,type='shared_detection',vehicle=j,source=i,hazard=hid))
        self.queue=pending
        tick=round(t/c.sensing_dt)
        # Same seed + time + sender/receiver gives paired exogenous loss samples.
        rng=np.random.default_rng(np.random.SeedSequence([self.seed,tick,811]));loss=rng.random((self.n,self.n))<self.loss
        velocity,acceleration,speed_rate,yaw_rate=ground_motion(s,self.p,self.road)
        for i in range(self.n):
            acknowledged=[j for j,previous in self.inbox[i].items() if t-previous['time']<=c.packet_ttl and self.radio[i,j]]
            ack_times={j:previous['time'] for j,previous in self.inbox[i].items() if j in acknowledged}
            packet=dict(time=t,state=s[i].copy(),ground_velocity=velocity[i],ground_acceleration=acceleration[i],
                speed_rate=speed_rate[i],yaw_rate=yaw_rate[i],position3=pos[i].copy(),known=sorted(self.known[i]),acknowledged=acknowledged+[i],ack_times=ack_times)
            for j in np.flatnonzero(self.radio[i]&~loss[i]):self.queue.append((t+c.packet_delay,i,int(j),packet));self.sent+=1
    def belief(self,observer,t,own):
        velocity,acceleration,speed_rate,yaw_rate=ground_motion(own,self.p,self.road)
        result={observer:dict(time=t,state=np.array(own),ground_velocity=velocity[0],ground_acceleration=acceleration[0],
            speed_rate=speed_rate[0],yaw_rate=yaw_rate[0],
            position3=radio_positions(own[None],self.road)[0],known=sorted(self.known[observer]))}
        for j,packet in self.inbox[observer].items():
            if t-packet['time']<=self.cfg.packet_ttl and self.radio[observer,j]:result[j]=packet
        return result
    def availability(self,observer,t):
        """Bilateral availability inferred from delayed delivered acknowledgments.

        This is the supervisor's information, not the simulator's true inbox mask.
        It can lag a physical link failure; no robust support guarantee is implied.
        """
        report=np.eye(self.n,dtype=bool)
        for i,packet in self.inbox[observer].items():
            if t-packet['time']<=self.cfg.packet_ttl and self.radio[observer,i]:
                report[observer,i]=True
                report[i,packet.get('acknowledged',[])]=True
        return report&report.T

    def leases(self,observer,t,belief,horizon):
        """Guaranteed cached bilateral data/radio availability over a short hold.

        No future successful random transmission is assumed. Received ack
        TIMESTAMPS must remain within TTL for the entire hold. Range uses a
        conservative 3-D travel bound from the delivered source positions.
        This statement is conditional on the stated surface-speed limit.
        """
        mask=np.eye(self.n,dtype=bool)
        receipts={observer:{j:q['time'] for j,q in self.inbox[observer].items()}}
        for i,q in belief.items():
            if i!=observer:receipts[i]=q.get('ack_times',{})
        for i in belief:
            for j in belief:
                if j<=i:continue
                qi,qj=belief[i],belief[j]
                expiry=min(receipts.get(i,{}).get(j,-1e6),receipts.get(j,{}).get(i,-1e6))+self.cfg.packet_ttl
                reach=self.p.speed_max*(2*horizon+max(0,t-qi['time'])+max(0,t-qj['time']))
                distance=np.linalg.norm(np.asarray(qi['position3'])-np.asarray(qj['position3']))
                if expiry>=t+horizon-1e-9 and distance+reach<self.cfg.radio_range:
                    mask[i,j]=mask[j,i]=True
        return mask

def extrapolate(packet,t):
    s=packet['state'].copy();age=max(0,t-packet['time'])
    s[:2]+=age*packet.get('ground_velocity',s[3]*np.array([np.cos(s[2]),np.sin(s[2])]))+.5*age*age*np.asarray(packet.get('ground_acceleration',[0.,0.]))
    s[3]=max(0.,s[3]+age*packet.get('speed_rate',0.));s[2]+=age*packet.get('yaw_rate',0.)
    return s
