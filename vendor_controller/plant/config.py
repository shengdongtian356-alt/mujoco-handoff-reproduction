from dataclasses import dataclass,asdict
from pathlib import Path
import json,hashlib
import numpy as np

@dataclass(frozen=True)
class Vehicle:
    mass:float=1200.
    length:float=3.
    width:float=1.85
    wheelbase:float=2.
    track:float=1.2
    wheel_radius:float=.27
    wheel_width:float=.18
    wheel_angle:float=np.deg2rad(32.)
    wheel_rate:float=np.deg2rad(28.)
    steer_tau:float=.18
    effort_tau:float=.2
    effort_rate:float=2.5
    force:float=1800.
    power:float=3000.
    brake:float=2600.
    rolling:float=.012
    drag:float=2.
    speed_max:float=3.5
    lateral_max:float=2.
    friction:float=.65
    grade_max:float=np.deg2rad(18.)
    roll_max:float=np.deg2rad(15.)
    roughness_max:float=.14
    @property
    def steer_max(self):return float(np.arctan(self.wheelbase*np.tan(self.wheel_angle)/(self.wheelbase+.5*self.track*np.tan(self.wheel_angle))))

@dataclass(frozen=True)
class Settings:
    duration:float=38.
    dt:float=.02
    control_dt:float=.1
    sensing_dt:float=.2
    packet_delay:float=.2
    packet_ttl:float=.65
    radio_range:float=36.
    camera_range:float=25.
    camera_halfangle:float=np.deg2rad(55.)
    camera_pitch:float=np.deg2rad(-9.)
    camera_height:float=1.45
    decision_time:float=3.
    join_deadline:float=22.
    group_time:float=12.
    group_deadline:float=31.
    hold:float=3.
    join_error:float=.7
    speed_error:float=.25
    clearance:float=.35
    blend_duration:float=2.
    rigidity_floor:float=.015
    prediction_dt:float=.1
    road_ymin:float=-25.
    road_ymax:float=30.

def make_scenario(seed=701,terrain=True):
    rng=np.random.default_rng(seed);p=Vehicle();cfg=Settings()
    xy=np.array([[25,-3],[25,3],[33,-3],[33,3],
                 [14,-9],[8,6],[19,12],[1,-14],[12,-19],[4,17],[-5,23],[4,27]],float)
    xy[4:]+=rng.uniform(-.55,.55,(8,2))
    speed=np.ones(12);speed[4:]=rng.uniform(.8,1.35,8)
    x=np.zeros((12,6));x[:,:2]=xy;x[:,3]=speed
    x[4:,2]=rng.uniform(-.055,.055,8)
    x[:,5]=(p.rolling*p.mass*9.81+p.drag*speed**2)/p.force
    hazards=[dict(id=0,kind='pothole',x=25.+rng.uniform(-1,1),y=-7.8,radius=2.,height=-.6),
             dict(id=1,kind='rock',x=34.,y=11.,radius=1.25,height=1.7),
             dict(id=2,kind='bump',x=49.,y=-17.,radius=2.5,height=.38),
             dict(id=3,kind='pothole',x=66.,y=7.,radius=1.5,height=-.45)] if terrain else []
    return dict(schema=2,seed=int(seed),name=f'terrain_seed{seed}' if terrain else f'flat_seed{seed}',
        vehicle=asdict(p),settings=asdict(cfg),initial=x.tolist(),
        cruise_speed=speed.tolist(),cruise_amplitude=[0.]*4+rng.uniform(.08,.2,8).tolist(),
        cruise_phase=rng.uniform(0,2*np.pi,12).tolist(),cruise_frequency=rng.uniform(.16,.3,12).tolist(),
        candidates=list(range(4,10)),initial_team=[0,1,2,3],
        terrain=dict(enabled=terrain,hill_height=3.,hill_x=47.,hill_y=-10.,hill_sx=14.,hill_sy=8.,hazards=hazards),
        notes='Identical vehicle parameters. Seeded independent smooth cruise intents; no position teleportation. Ideal geometric camera detection, no image classifier.')

def save(path,data):
    def convert(value):
        if isinstance(value,np.ndarray):return value.tolist()
        if isinstance(value,np.generic):return value.item()
        raise TypeError(type(value).__name__)
    Path(path).write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False,default=convert),encoding='utf8')
def fingerprint(sc):return hashlib.sha256(json.dumps(sc,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def validate(sc):
    assert sc['schema']==2 and np.shape(sc['initial'])==(12,6)
    assert np.isfinite(np.array(sc['initial'])).all()
    p=Vehicle(**sc['vehicle']);cfg=Settings(**sc['settings'])
    assert p.mass>0 and p.force>0 and p.power>0 and 0<cfg.dt<=.02
    assert p.width>=p.track+2*p.wheel_radius*np.sin(p.wheel_angle)+p.wheel_width
    for val in [cfg.duration,cfg.control_dt,cfg.sensing_dt,cfg.packet_delay]:assert abs(val/cfg.dt-round(val/cfg.dt))<1e-8
    assert len(set(sc['candidates']))==len(sc['candidates']) and not(set(sc['candidates'])&set(sc['initial_team']))
    return p,cfg
