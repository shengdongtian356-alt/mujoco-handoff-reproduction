"""Predeclared contact-plant portability study; no outcome filtering."""
import sys,json,hashlib,platform,time,argparse,importlib.metadata
from pathlib import Path
from integration_v2 import ROOT,run_one
from core import save
from task_factory import task
import mujoco,numpy,scipy
METHODS=['role_edge','role_taylor','role_minorant']
def protocol():
    return dict(seeds=list(range(85001,85013)),families=['nominal']*4+['heavy']*4+['obstacle']*4,
        methods=METHODS,release_deadline_s=32.,duration_s=65.,native_timestep_s=.00125,record_dt_s=.05,
        control_dt_s=.1,certificate_budget_s=.1,conditional_planar_acceleration_bound=4.,
        radio_range_m=50.,radio_ttl_s=3.,radio_delay_s=.2,support_floor=.02,
        information='Surveyed elevation and pits; rocks detected by actual cone/ray casts and delayed radio reports.',
        scope='External-plant portability of three certificate portfolios. Common nominal proposal, controller, sensor/radio realizations and contact model. Not a reproduction of published complete controllers.',
        old_member_speed_reserve_mps=1.2,tire_shape='ellipsoid',pilot='contact_validation aborted after eight complete executions due exit contact spikes; all pilot results retained and excluded',
        policy='No stopping at positive results, no dropping failures. One common proposal per seed; no alternate replacement after withdrawal. Rotated method order. Fresh native world per arm. All raw native states saved.',
        source_sha256={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in ['plant_native_v2.py','integration_v2.py','geometry_helpers.py','study_v2.py']},
        controller_sha256=json.loads((ROOT/'CONTROLLER_PROVENANCE.json').read_text('utf8'))['copied_verbatim'],
        environment=dict(python=sys.version,platform=platform.platform(),mujoco=mujoco.__version__,numpy=numpy.__version__,scipy=scipy.__version__))
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',default='contact_validation_v2');a=ap.parse_args()
    assert not Path(a.out).is_absolute() and '..' not in Path(a.out).parts
    p=protocol();base=ROOT/a.out;base.mkdir(exist_ok=True);pp=base/'protocol.json'
    if pp.exists():assert json.loads(pp.read_text('utf8'))==p,'Frozen protocol differs; use a new study folder instead'
    else:save(pp,p)
    rows=[];start=time.perf_counter()
    for number,(seed,family) in enumerate(zip(p['seeds'],p['families'])):
        for name,value in p['source_sha256'].items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==value,'Frozen driver/model mutated'
        for name,value in p['controller_sha256'].items():assert hashlib.sha256((ROOT/'vendor_controller'/name).read_bytes()).hexdigest()==value,'Frozen controller mutated'
        sc=task(seed,family);sc['settings'].update(packet_delay=p['radio_delay_s'],packet_ttl=p['radio_ttl_s'],radio_range=p['radio_range_m'])
        sc.update(support_floor=p['support_floor'],release_deadline=p['release_deadline_s'],certificate_budget_s=p['certificate_budget_s'],contact_acceleration_bound=p['conditional_planar_acceleration_bound'])
        proposal=None;order=METHODS[number%3:]+METHODS[:number%3]
        for method in order:
            folder=f'{a.out}/{seed}/{method}';summary=ROOT/folder/'summary.json'
            common=base/str(seed)/'common_proposal.json'
            if summary.exists():
                result=json.loads(summary.read_text('utf8'));proposal=json.loads(common.read_text('utf8')) if common.exists() else None
            else:
                result,proposal=run_one(sc,folder,method,proposal)
                if proposal is not None and not common.exists():save(common,proposal)
            rows.append(result);save(base/'aggregate.json',dict(complete=False,results=rows,wall_s=time.perf_counter()-start))
            print(seed,family,method,'SUCCESS' if result['success'] else result['status'],'release',result['release_time'],'violations',result['violations'],flush=True)
    save(base/'aggregate.json',dict(complete=True,results=rows,wall_s=time.perf_counter()-start))
if __name__=='__main__':main()
