"""Native viewer of saved states produced by actual mj_step closed loops."""
import argparse,json,time
import numpy as np
from plant_native_v2 import ROOT,mj
from core import reference

LABELS={'role_edge':'强化逐边认证','role_taylor':'共享 Taylor 认证','role_minorant':'互补共享几何认证'}
class ContactReplay:
    def __init__(self,seed,method,base='contact_validation_v2'):
        self.seed=seed;self.method=method;f=ROOT/base/str(seed)/method
        self.sc=json.loads((f/'scenario.json').read_text('utf8'));self.summary=json.loads((f/'summary.json').read_text('utf8'));self.k=self.summary['candidate']
        self.model=mj.MjModel.from_xml_path(str(f/'model.xml'));self.model.hfield_data[:]=np.load(f/'hfield.npy');self.data=mj.MjData(self.model)
        with np.load(f/'mujoco_trace.npz') as z:self.d={k:z[k].copy() for k in z.files}
        with np.load(f/'physics_trace.npz') as z:self.physical={k:z[k].copy() for k in z.files}
        with np.load(f/'trajectory.npz') as z:self.topology={k:z[k].copy() for k in z.files}
        with np.load(f/'mujoco_telemetry.npz') as z:self.telemetry={k:z[k].copy() for k in z.files}
        self.refs=np.array([self.model.site(f'reference_{i}').id for i in range(len(self.sc['initial']))])
        self.bodies=np.array([self.model.body(f'car_{i}').id for i in range(len(self.refs))])
        for i in range(len(self.refs)):
            self.model.geom(f'chassis_{i}').rgba[:]=[.97,.66,.15,1] if i==self.k else ([.73,.33,.63,1] if i==5 else ([.14,.40,.57,1] if i<5 else [.54,.62,.64,1]))
        self.model.vis.global_.ipd=0
    def pose(self,t):
        n=int(np.clip(np.searchsorted(self.d['time'],t+1e-8,side='right')-1,0,len(self.d['time'])-1));self.index=n
        self.data.qpos[:]=self.d['qpos'][n];self.data.qvel[:]=self.d['qvel'][n];self.data.ctrl[:]=self.d['ctrl'][n];self.data.time=float(self.d['time'][n]);mj.mj_forward(self.model,self.data)
        self.control_index=int(np.clip(np.searchsorted(self.topology['time'],t+1e-8,side='right')-1,0,len(self.topology['time'])-1))
        self.physical_index=int(np.argmin(abs(self.physical['time']-self.data.time)))
    def camera(self,t):
        c=mj.MjvCamera();ref,_=reference(self.sc,t);c.lookat[:]=[ref[0]-10,ref[1],1.2];c.distance=66;c.azimuth=105;c.elevation=-48;return c
    def lines(self,scene):
        weights=self.physical['weights'][self.physical_index];pts=self.data.site_xpos[self.refs]+[0,0,1.1]
        for i,j in zip(*np.where(np.triu(weights,1)>1e-8)):
            g=scene.geoms[scene.ngeom];color=[.96,.65,.13,1] if self.k in [i,j] else ([.78,.3,.68,1] if 5 in [i,j] else [.08,.73,.72,1])
            mj.mjv_initGeom(g,mj.mjtGeom.mjGEOM_CAPSULE,np.zeros(3),np.zeros(3),np.eye(3).ravel(),np.array(color,np.float32));mj.mjv_connector(g,mj.mjtGeom.mjGEOM_CAPSULE,.03+.045*float(weights[i,j]),pts[i],pts[j]);scene.ngeom+=1
    def render(self,renderer,t,onboard=False):
        self.pose(t);renderer.update_scene(self.data,camera=f'onboard_{self.k if self.k is not None else 5}' if onboard else self.camera(t))
        # Graph lines are an explanatory overlay, never part of sensor RGB.
        if not onboard:self.lines(renderer.scene)
        return renderer.render()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,default=85001);ap.add_argument('--method',default='role_minorant',choices=list(LABELS));ap.add_argument('--onboard',action='store_true');ap.add_argument('--qa-log-keys',action='store_true');a=ap.parse_args();r=ContactReplay(a.seed,a.method)
    import mujoco.viewer
    controls=dict(t=.05,paused=False,onboard=a.onboard,lines=True)
    def key(code):
        if a.qa_log_keys:print('NATIVE KEY',code,flush=True)
        if code==32:controls['paused']=not controls['paused']
        elif code==67:controls['onboard']=not controls['onboard']
        elif code==76:controls['lines']=not controls['lines']
        elif code==262:controls['t']=min(65.,controls['t']+2.)
        elif code==263:controls['t']=max(.05,controls['t']-2.)
    with mujoco.viewer.launch_passive(r.model,r.data,key_callback=key) as v:
        cam=r.camera(0);v.cam.lookat[:]=cam.lookat;v.cam.distance=cam.distance;v.cam.azimuth=cam.azimuth;v.cam.elevation=cam.elevation
        if a.onboard:v.cam.type=mj.mjtCamera.mjCAMERA_FIXED;v.cam.fixedcamid=r.model.camera(f'onboard_{r.k if r.k is not None else 5}').id
        previous=time.perf_counter()
        logged=previous
        while v.is_running():
            now=time.perf_counter()
            if not controls['paused']:controls['t']=(controls['t']+(now-previous)*2)%65.
            previous=now;t=controls['t']
            with v.lock():
                r.pose(t);v.user_scn.ngeom=0
                if controls['lines'] and not controls['onboard']:r.lines(v.user_scn)
                if controls['onboard']:
                    v.cam.type=mj.mjtCamera.mjCAMERA_FIXED;v.cam.fixedcamid=r.model.camera(f'onboard_{r.k if r.k is not None else 5}').id
                else:
                    v.cam.type=mj.mjtCamera.mjCAMERA_FREE;v.cam.lookat[:]=r.camera(t).lookat
            v.sync();time.sleep(.015)
            if a.qa_log_keys and now-logged>.2:
                print('NATIVE STATE',json.dumps(dict(native_t=r.data.time,**controls)),flush=True);logged=now
if __name__=='__main__':main()
