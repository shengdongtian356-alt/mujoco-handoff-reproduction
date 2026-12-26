"""Freeze fresh paired tasks before execution; alternate method order.

One process runs all timed methods sequentially. No old trials are pooled.
"""
import argparse,hashlib,json,time,platform,importlib.metadata
from core import ROOT,save
from task_factory import task
from benefit_pilots import pair

def sources():
    return {p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in list(ROOT.glob('*.py'))+list((ROOT/'plant').glob('*.py'))}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--phase',default='fresh_validation');ap.add_argument('--count',type=int,default=24);ap.add_argument('--start',type=int,default=51001);ap.add_argument('--diagnostic',action='store_true');args=ap.parse_args()
    base=ROOT/args.phase;assert not (base/'protocol.json').exists()
    scenarios=[]
    if args.diagnostic:
        sc=json.loads((ROOT.parent/'why_better_lab/fresh_validation/47002/box_warm/scenario.json').read_text('utf8'));sc.pop('method',None);scenarios=[sc]
        methods=['box_warm','portfolio','hybrid']
    else:
        methods=['box_warm','portfolio']
        for i in range(args.count):
            sc=task(args.start+i,['nominal','obstacle','heavy'][i//4%3])
            delay,floor=[(.2,.030),(.55,.030),(.6,.035),(.8,.040)][i%4]
            sc['settings'].update(packet_delay=delay,packet_ttl=3.,radio_range=50.)
            sc.update(support_floor=floor,release_deadline=28.,certificate_budget_s=.1)
            scenarios.append(sc)
    protocol=dict(cases=scenarios,methods=methods,sources=sources(),old_case_diagnostic=args.diagnostic,
        python=platform.python_version(),packages={k:importlib.metadata.version(k) for k in ['numpy','scipy']},
        hypothesis='Portfolio runs IDENTICAL entire strong baseline first, including original-root optimized fallback/cache. Only if no verified baseline proof, call shared6/9/10 when remaining measured budget exceeds predicted cost+reserve. Total100ms actual watchdog still decides. Same plant, causal boxes, nominal proposal and information.',
        selection='Fresh seeds and all outcomes retained;24 worlds=2 replicates of3 families*4 delay/floor regimes; alternate method order by seed. Old47002 diagnostic kept separate.',
        outcomes='Release<=28s, actual physical departure,8s settling after departure, sampled physical constraints. Small N is reported; no significance presumption.',
        timing='Sequential methods on same machine. Fixed simulation clock; actual total CPU wall affects watchdog, not extra physics time.')
    save(base/'protocol.json',protocol)
    for name in protocol['sources']:
        p=base/'source_snapshot'/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((ROOT/name).read_bytes())
    rows=[];start=time.perf_counter()
    for sc in scenarios:
        assert sources()==protocol['sources'],'Source mutation during frozen study'
        order=methods if sc['seed']%2 else list(reversed(methods))
        rows+=pair(sc,base,order);save(base/'aggregate.json',dict(complete=False,results=rows,elapsed_s=time.perf_counter()-start))
    save(base/'aggregate.json',dict(complete=True,results=rows,elapsed_s=time.perf_counter()-start))

if __name__=='__main__':main()
