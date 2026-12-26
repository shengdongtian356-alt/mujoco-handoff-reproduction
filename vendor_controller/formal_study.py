"""Predeclared fresh paired cases; never overwrite a frozen phase."""
import argparse,hashlib,time,platform,importlib.metadata
from core import ROOT,save
from task_factory import task
from benefit_pilots import pair
from matrix_cube import warmup

def sources():
    files=list(ROOT.glob('*.py'))+list((ROOT/'plant').glob('*.py'))
    return {p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--phase',default='validation_v2');ap.add_argument('--count',type=int,default=12);ap.add_argument('--start',type=int,default=43001);args=ap.parse_args()
    base=ROOT/args.phase
    if (base/'protocol.json').exists():raise RuntimeError('Frozen phase already exists')
    scenarios=[]
    for i in range(args.count):
        sc=task(args.start+i,['nominal','obstacle','heavy'][i//4%3])
        delay,floor=[(.2,.030),(.55,.030),(.6,.035),(.8,.040)][i%4]
        sc['settings'].update(packet_delay=delay,packet_ttl=3.,radio_range=50.)
        sc.update(support_floor=floor,release_deadline=28.)
        scenarios.append(sc)
    protocol=dict(kind='fresh frozen paired closed-loop study',sources=sources(),cases=scenarios,
        methods=['root','box','sdp_hybrid','hybrid'],
        python=platform.python_version(),packages={k:importlib.metadata.version(k) for k in ['numpy','scipy','cvxpy','clarabel']},
        controller='Identical causal nominal candidate/path selector, readiness geometry feedback, height-field Ackermann vehicle and obstacle navigation',
        difference='Execution certificate only; same cached-eta and fast ball root front-end. Root optimizes original Young parameters; box falls back to optimized independent anisotropic box cone; SDP falls back to published matrix-cube condition with verified witness repair; hybrid falls back to shared affine partial vertices9 then10. All recovery methods can try original optimized root LAST and reuse its parameters, never stale proofs.',
        budget='Each call: ALL enclosure generation + search + proof verification <=100ms, otherwise zero topology progress. SDP structural templates precompiled without task values, warm starts allowed.',
        outcomes='Full65s physical traces: release<=28s, actual lateral departure>14m,8s sustained post-handoff formation, quorum, free vehicle progress and fleet progress, and all monitored physical constraints.',
        failures='All frozen cases retained, no extra seeded repeats chosen by outcome. UNKNOWN is inability to certify, never physical infeasibility.',
        scope='2D bearing support on non-flat road; finite-error physical enclosure conditional on exact historical packets and known terrain. Ideal geometric camera, no learned image perception. Common one-proposal policy isolates execution mechanism.')
    save(base/'protocol.json',protocol)
    for name in protocol['sources']:
        path=base/'source_snapshot'/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes((ROOT/name).read_bytes())
    before=time.perf_counter();warmup();save(base/'solver_setup.json',dict(wall_s=time.perf_counter()-before,task_data_used=False))
    rows=[]
    for sc in scenarios:
        assert sources()==protocol['sources'],'Frozen source changed during timing'
        rows+=pair(sc,base,protocol['methods']);save(base/'aggregate.json',dict(complete=False,results=rows))
    save(base/'aggregate.json',dict(complete=True,results=rows))

if __name__=='__main__':main()
