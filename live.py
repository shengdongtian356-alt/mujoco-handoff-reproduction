"""Run controller against mj_step while displaying the actual evolving world."""
import argparse,time,json
from datetime import datetime
import numpy as np
import integration_v2 as integration
from plant_native_v2 import ContactWorld,mj,ROOT
from core import reference
from task_factory import task
WORLD=None

class DisplayedWorld(ContactWorld):
    def __init__(self,sc):
        super().__init__(sc)
        global WORLD
        WORLD=self
        self.weights=np.zeros((self.n,self.n))
        import mujoco.viewer
        self.viewer=mujoco.viewer.launch_passive(self.model,self.data)
        self.viewer.cam.distance=65;self.viewer.cam.azimuth=105;self.viewer.cam.elevation=-48
    def advance(self,u,duration):
        if not self.viewer.is_running():raise KeyboardInterrupt('Viewer closed; partial run preserved')
        with self.viewer.lock():
            s=super().advance(u,duration);ref,_=reference(self.sc,self.data.time);self.viewer.cam.lookat[:]=[ref[0]-10,ref[1],1.2]
            scene=self.viewer.user_scn;scene.ngeom=0;pts=self.data.site_xpos[self.refs]+[0,0,1.1]
            for i,j in zip(*np.where(np.triu(self.weights,1)>1e-8)):
                g=scene.geoms[scene.ngeom];color=[.78,.3,.68,1] if 5 in [i,j] else ([.96,.65,.13,1] if i>=6 or j>=6 else [.08,.73,.72,1])
                mj.mjv_initGeom(g,mj.mjtGeom.mjGEOM_CAPSULE,np.zeros(3),np.zeros(3),np.eye(3).ravel(),np.array(color,np.float32));mj.mjv_connector(g,mj.mjtGeom.mjGEOM_CAPSULE,.03+.045*float(self.weights[i,j]),pts[i],pts[j]);scene.ngeom+=1
        self.viewer.sync();return s
    def save(self,folder):
        super().save(folder);self.viewer.close()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,default=85001);ap.add_argument('--method',default='role_minorant',choices=['role_edge','role_taylor','role_minorant']);a=ap.parse_args()
    saved=ROOT/f'contact_validation_v2/{a.seed}/{a.method}/scenario.json'
    if saved.exists():sc=json.loads(saved.read_text('utf8'))
    else:
        sc=task(a.seed,'nominal');sc['settings'].update(packet_delay=.2,packet_ttl=3.,radio_range=50.);sc.update(support_floor=.02,release_deadline=32.,certificate_budget_s=.1,contact_acceleration_bound=4.)
    integration.ContactWorld=DisplayedWorld
    original_support=integration.experiment.support
    def display_support(x,weights,plan=None):
        if WORLD is not None and np.shape(x)==(WORLD.n,2) and np.max(abs(x-WORLD.state()[:,:2]))<1e-6:WORLD.weights=np.array(weights,copy=True)
        return original_support(x,weights,plan)
    integration.experiment.support=display_support
    f=f'live_runs/{datetime.now():%Y%m%d_%H%M%S}_{a.seed}_{a.method}'
    try:result,_=integration.run_one(sc,f,a.method);print(result)
    finally:integration.experiment.support=original_support
if __name__=='__main__':main()
