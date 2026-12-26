"""Actual free-body four-wheel vehicle/contact plant. No trajectory forcing."""
from pathlib import Path
import sys,json,xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj
ROOT=Path(__file__).resolve().parent
SOURCE=ROOT/'vendor_controller'
sys.path.insert(0,str(SOURCE))
from plant.config import Vehicle
from plant.terrain import Road
from plant.physics import effort_flow,wheel_angles,wrap
from geometry_helpers import quaternion,color

class ContactWorld:
    def __init__(self,sc,dt=.00125):
        self.sc=sc;self.p=p=Vehicle(**sc['vehicle']);self.road=Road(sc['terrain']);self.n=len(sc['initial']);self.dt=dt
        root=ET.Element('mujoco',model='Closed-loop Ackermann contact plant')
        ET.SubElement(root,'compiler',angle='radian',autolimits='true')
        ET.SubElement(root,'option',timestep=str(dt),gravity='0 0 -9.81',integrator='implicitfast',solver='Newton',iterations='100',noslip_iterations='5',impratio='10',tolerance='1e-10',cone='elliptic',jacobian='sparse')
        default=ET.SubElement(root,'default');ET.SubElement(default,'geom',friction=f'{p.friction} .003 .0001',solref='.045 1',solimp='.95 .99 .002',condim='4')
        visual=ET.SubElement(root,'visual');ET.SubElement(visual,'global',offwidth='1440',offheight='900');ET.SubElement(visual,'headlight',ambient='.18 .18 .18',diffuse='.42 .42 .42')
        asset=ET.SubElement(root,'asset');ET.SubElement(asset,'hfield',name='road',nrow='257',ncol='961',size='120 32 3 .4')
        ET.SubElement(asset,'texture',type='skybox',builtin='gradient',rgb1='.5 .64 .74',rgb2='.90 .94 .97',width='256',height='512')
        world=ET.SubElement(root,'worldbody');ET.SubElement(world,'light',pos='60 0 70',dir='0 0 -1',directional='true',diffuse='.4 .4 .4')
        self.x=np.linspace(-70,170,961);self.y=np.linspace(-32,32,257);xx,yy=np.meshgrid(self.x,self.y);z=self.road.height(xx,yy);self.zmin=float(z.min());self.zmax=max(float(z.max()),self.zmin+.01)
        asset.find('hfield').set('size',f'120 32 {self.zmax-self.zmin} .4')
        ET.SubElement(world,'geom',name='terrain',type='hfield',hfield='road',pos=f'50 0 {self.zmin}',rgba='.5 .56 .59 1',group='0')
        for h in sc['terrain']['hazards']:
            if h['kind']=='rock':ET.SubElement(world,'geom',name=f"hazard_{h['id']}",type='ellipsoid',pos=f"{h['x']} {h['y']} {float(self.road.height(h['x'],h['y']))+h['height']/2}",size=f"{h['radius']} {h['radius']} {h['height']/2}",rgba='.42 .35 .27 1',group='0')
        actuators=ET.SubElement(root,'actuator');contacts=ET.SubElement(root,'contact');pose=self.road.pose(np.array(sc['initial']),p)
        self.initial_rotation=np.stack((pose['forward'],pose['left'],pose['up']),axis=-1)
        for i,s in enumerate(sc['initial']):
            body=ET.SubElement(world,'body',name=f'car_{i}',pos=f"{s[0]} {s[1]} {pose['z'][i]+p.wheel_radius}",quat=' '.join(map(str,quaternion(self.initial_rotation[i]))))
            ET.SubElement(body,'freejoint',name=f'free_{i}')
            ET.SubElement(body,'geom',name=f'chassis_{i}',type='box',pos=f'{p.wheelbase/2} 0 .35',size=f'{p.length/2} {p.width/2} .28',mass=str(p.mass-92),rgba=' '.join(map(str,color(i,None))),group='1')
            ET.SubElement(body,'geom',type='box',pos=f'{p.wheelbase/2+.55} 0 .78',size='.45 .72 .2',mass='0',contype='0',conaffinity='0',rgba='.15 .25 .32 1',group='1')
            ET.SubElement(body,'site',name=f'reference_{i}',pos=f'0 0 {-p.wheel_radius}',size='.005',rgba='0 0 0 0')
            cam=ET.SubElement(body,'body',name=f'sensor_{i}',pos=f'0 0 {sc["settings"]["camera_height"]-p.wheel_radius}')
            # Camera convention: look down local -Z, local +Y is camera up.
            forward=np.array([np.cos(sc['settings']['camera_pitch']),0,np.sin(sc['settings']['camera_pitch'])]);right=np.cross(forward,[0,0,1]);right/=np.linalg.norm(right);up=np.cross(right,forward)
            ET.SubElement(cam,'camera',name=f'onboard_{i}',quat=' '.join(map(str,quaternion(np.column_stack((right,up,-forward))))),fovy=str(2*sc['settings']['camera_halfangle']*180/np.pi))
            for j,(cx,cy) in enumerate([(p.wheelbase,p.track/2),(p.wheelbase,-p.track/2),(0,p.track/2),(0,-p.track/2)]):
                corner=ET.SubElement(body,'body',name=f'corner_{i}_{j}',pos=f'{cx} {cy} 0')
                ET.SubElement(corner,'joint',name=f'susp_{i}_{j}',type='slide',axis='0 0 1',range='-.12 .12',stiffness=str(p.mass*9.81/(4*.035)),springref='-.035',damping='6000')
                ET.SubElement(corner,'inertial',mass='2',pos='0 0 0',diaginertia='.02 .02 .02')
                parent=corner
                if j<2:
                    parent=ET.SubElement(corner,'body',name=f'knuckle_{i}_{j}')
                    ET.SubElement(parent,'joint',name=f'steer_{i}_{j}',type='hinge',axis='0 0 1',range=f'{-p.wheel_angle} {p.wheel_angle}',damping='5',armature='5')
                    ET.SubElement(parent,'inertial',mass='2',pos='0 0 0',diaginertia='.03 .03 .03')
                    ET.SubElement(actuators,'velocity',name=f'steering_{i}_{j}',joint=f'steer_{i}_{j}',kv='1000',ctrlrange=f'{-p.wheel_rate*.65} {p.wheel_rate*.65}',forcerange='-1000 1000')
                wheel=ET.SubElement(parent,'body',name=f'wheel_{i}_{j}')
                ET.SubElement(contacts,'exclude',body1=f'car_{i}',body2=f'wheel_{i}_{j}')
                ET.SubElement(wheel,'joint',name=f'spin_{i}_{j}',type='hinge',axis='0 1 0',damping='.05',frictionloss=str(p.rolling*p.mass*9.81*p.wheel_radius/4),armature='.15')
                ET.SubElement(wheel,'geom',name=f'tire_{i}_{j}',type='ellipsoid',size=f'{p.wheel_radius} {p.wheel_width/2} {p.wheel_radius}',mass='20',rgba='.09 .11 .13 1',group='1')
                ET.SubElement(wheel,'geom',type='box',size=f'{p.wheel_radius*.7} {p.wheel_width/2+.002} .025',mass='0',contype='0',conaffinity='0',rgba='.65 .72 .75 1',group='1')
                ET.SubElement(actuators,'motor',name=f'drive_{i}_{j}',joint=f'spin_{i}_{j}',ctrlrange=f'{-p.brake*p.wheel_radius/4} {p.force*p.wheel_radius/4}')
        self.xml=ET.tostring(root,encoding='unicode');self.model=mj.MjModel.from_xml_string(self.xml);self.data=mj.MjData(self.model)
        self.model.hfield_data[:]=((z-self.zmin)/(self.zmax-self.zmin)).ravel()
        self.bodies=np.array([self.model.body(f'car_{i}').id for i in range(self.n)])
        self.refs=np.array([self.model.site(f'reference_{i}').id for i in range(self.n)])
        self.freeq=np.array([self.model.joint(f'free_{i}').qposadr[0] for i in range(self.n)])
        self.freev=np.array([self.model.joint(f'free_{i}').dofadr[0] for i in range(self.n)])
        self.spin_q=np.array([[self.model.joint(f'spin_{i}_{j}').qposadr[0] for j in range(4)] for i in range(self.n)])
        self.spin_v=np.array([[self.model.joint(f'spin_{i}_{j}').dofadr[0] for j in range(4)] for i in range(self.n)])
        self.steer_q=np.array([[self.model.joint(f'steer_{i}_{j}').qposadr[0] for j in range(2)] for i in range(self.n)])
        self.steer_v=np.array([[self.model.joint(f'steer_{i}_{j}').dofadr[0] for j in range(2)] for i in range(self.n)])
        self.drive_ids=np.array([[self.model.actuator(f'drive_{i}_{j}').id for j in range(4)] for i in range(self.n)])
        self.steer_ids=np.array([[self.model.actuator(f'steering_{i}_{j}').id for j in range(2)] for i in range(self.n)])
        self.terrain_geom=self.model.geom('terrain').id
        self.is_tire=np.zeros(self.model.ngeom,dtype=bool)
        for i in range(self.n):
            for j in range(4):self.is_tire[self.model.geom(f'tire_{i}_{j}').id]=True
        self.effort=np.zeros(self.n);self.steps=0;self.telemetry=[];self.high=[];self.current_u=np.zeros((self.n,2));self.previous_velocity=np.zeros((self.n,2));self.acceleration=np.zeros((self.n,2))
        # Standing suspension equilibration is initialization, not task motion.
        for _ in range(round(.5/dt)):mj.mj_step(self.model,self.data)
        for i,s in enumerate(sc['initial']):
            self.data.qvel[self.freev[i]:self.freev[i]+3]=s[3]*self.initial_rotation[i,:,0]
            self.data.qvel[self.spin_v[i]]=s[3]/p.wheel_radius
        self.effort=np.array(sc['initial'])[:,5].copy();self.data.time=0;mj.mj_forward(self.model,self.data)
        self.previous_velocity=self.velocity().copy();self.initial_state=self.state().copy()
        self.micro_peak=dict(acceleration=0.,power=0.,wheel_angle=0.,wheel_rate=0.,speed=0.,lateral=0.,unexpected_contacts=0)
    def velocity(self):
        return self.velocity3()[:,:2]
    def velocity3(self):
        # Free-joint angular velocity is local, translation is global. Convert
        # angular motion and the rear-reference offset into world coordinates.
        q=self.data.qpos[self.freeq[:,None]+np.arange(3,7)];a=q[:,0,None];b=q[:,1:]
        def rotate(v):return v+2*np.cross(b,np.cross(b,v)+a*v)
        angular=rotate(self.data.qvel[self.freev[:,None]+np.arange(3,6)])
        offset=rotate(np.tile([0.,0.,-self.p.wheel_radius],(self.n,1)))
        return self.data.qvel[self.freev[:,None]+np.arange(3)]+np.cross(angular,offset)
    def state(self):
        R=self.data.xmat[self.bodies].reshape(-1,3,3);yaw=np.arctan2(R[:,1,0],R[:,0,0]);angles=self.data.qpos[self.steer_q]
        curvature=np.mean(np.tan(angles)/(self.p.wheelbase+np.tan(angles)*np.array([self.p.track/2,-self.p.track/2])),axis=1)
        vel=self.velocity();speed=np.sum(vel*np.column_stack((np.cos(yaw),np.sin(yaw))),axis=1)
        return np.column_stack((self.data.site_xpos[self.refs,:2],yaw,speed,np.arctan(self.p.wheelbase*curvature),self.effort))
    def advance(self,u,duration):
        p=self.p;u=np.asarray(u);self.current_u=u.copy()
        for _ in range(round(duration/self.dt)):
            s=self.state();self.effort=effort_flow(self.effort,u[:,0],self.dt,p)
            target=s.copy();target[:,4]=np.clip(u[:,1],-p.steer_max,p.steer_max);target_angles=wheel_angles(target,p)[:,:2]
            target_angles=np.clip(target_angles,-p.wheel_angle*.92,p.wheel_angle*.92)
            rate=np.clip((target_angles-self.data.qpos[self.steer_q])/p.steer_tau,-p.wheel_rate*.65,p.wheel_rate*.65)
            self.data.ctrl[self.steer_ids]=rate
            omega=self.data.qvel[self.spin_v];speed=np.abs(s[:,3]);force=np.maximum(self.effort,0)*np.minimum(p.force,p.power/np.maximum(speed,.15))
            torque=force[:,None]*p.wheel_radius/4*np.ones((self.n,4));positive_power=np.sum(np.maximum(torque*omega,0),axis=1)
            torque*=np.minimum(1,.85*p.power/np.maximum(positive_power,1e-12))[:,None]
            # Disc brakes are bounded dissipative joint friction, including
            # static holding at zero speed. They are not reverse drive motors.
            brake=np.maximum(-self.effort,0)*p.brake*p.wheel_radius/4
            self.model.dof_frictionloss[self.spin_v]=p.rolling*p.mass*9.81*p.wheel_radius/4+brake[:,None]
            self.data.ctrl[self.drive_ids]=torque
            self.data.xfrc_applied[:]=0
            vel=self.velocity();v=np.linalg.norm(vel,axis=1);self.data.xfrc_applied[self.bodies,:2]=-p.drag*v[:,None]*vel
            mj.mj_step(self.model,self.data);self.steps+=1
            nextv=self.velocity();self.acceleration=(nextv-self.previous_velocity)/self.dt;self.previous_velocity=nextv.copy()
            self.micro_peak['acceleration']=max(self.micro_peak['acceleration'],float(np.max(np.linalg.norm(self.acceleration,axis=1))))
            self.micro_peak['power']=max(self.micro_peak['power'],float(np.max(np.sum(np.maximum(self.data.actuator_force[self.drive_ids]*self.data.qvel[self.spin_v],0),axis=1))))
            self.micro_peak['wheel_angle']=max(self.micro_peak['wheel_angle'],float(np.max(abs(self.data.qpos[self.steer_q]))))
            self.micro_peak['wheel_rate']=max(self.micro_peak['wheel_rate'],float(np.max(abs(self.data.qvel[self.steer_v]))))
            self.micro_peak['speed']=max(self.micro_peak['speed'],float(np.max(np.linalg.norm(self.velocity3(),axis=1))))
            self.micro_peak['lateral']=max(self.micro_peak['lateral'],float(np.max(abs(np.sum(self.acceleration*np.column_stack((-np.sin(s[:,2]),np.cos(s[:,2]))),axis=1)))))
            a=self.data.contact.geom1;b=self.data.contact.geom2
            unexpected=int(np.count_nonzero(~(((a==self.terrain_geom)&self.is_tire[b])|((b==self.terrain_geom)&self.is_tire[a]))))
            self.micro_peak['unexpected_contacts']=max(self.micro_peak['unexpected_contacts'],unexpected)
            if self.steps%round(.05/self.dt)==0:
                mj.mj_forward(self.model,self.data)
                self.high.append((float(self.data.time),self.data.qpos.copy(),self.data.qvel.copy(),self.data.ctrl.copy(),int(self.data.ncon),self.state().copy()))
        mj.mj_forward(self.model,self.data)
        self.telemetry.append(self.measure());return self.state()
    def measure(self):
        s=self.state();omega=self.data.qvel[self.spin_v];torque=self.data.actuator_force[self.drive_ids]
        power=np.sum(np.maximum(torque*omega,0),axis=1);R=self.data.xmat[self.bodies].reshape(-1,3,3)
        lateral=np.sum(self.acceleration*np.column_stack((-np.sin(s[:,2]),np.cos(s[:,2]))),axis=1)
        return dict(time=float(self.data.time),power=power,force=np.sum(torque,axis=1)/self.p.wheel_radius,wheel_angles=np.c_[self.data.qpos[self.steer_q],np.zeros((self.n,2))],wheel_rates=np.c_[self.data.qvel[self.steer_v],np.zeros((self.n,2))],lateral=lateral,acceleration=self.acceleration.copy(),grade=np.arcsin(np.clip(R[:,2,0],-1,1)),roll=np.arctan2(R[:,2,1],R[:,2,2]),pitch=np.arcsin(np.clip(R[:,2,0],-1,1)),height=self.data.site_xpos[self.refs,2].copy(),body_rotation=R.copy(),speed=s[:,3].copy(),contacts=int(self.data.ncon))
    def save(self,folder):
        folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);(folder/'model.xml').write_text(self.xml,encoding='utf8');np.save(folder/'hfield.npy',self.model.hfield_data)
        np.savez_compressed(folder/'mujoco_trace.npz',time=np.array([r[0] for r in self.high]),qpos=np.array([r[1] for r in self.high]),qvel=np.array([r[2] for r in self.high]),ctrl=np.array([r[3] for r in self.high]),contacts=np.array([r[4] for r in self.high]),state=np.array([r[5] for r in self.high]))
        if self.telemetry:np.savez_compressed(folder/'mujoco_telemetry.npz',**{k:np.array([r[k] for r in self.telemetry]) for k in self.telemetry[0]})
