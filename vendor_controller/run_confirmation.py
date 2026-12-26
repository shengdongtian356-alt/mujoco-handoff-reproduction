"""Fresh fixed-size confirmation. No tuning, no favorable-case stopping."""
import argparse,hashlib,time,platform,importlib.metadata
from core import ROOT,save
from task_factory import task
from benefit_pilots import pair

METHODS=['role_edge','role_taylor','role_minorant']
def sources():return {p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in list(ROOT.glob('*.py'))+list((ROOT/'plant').glob('*.py'))+list((ROOT/'references/omrs_source/src').rglob('*.py'))}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--phase',choices=['loaded_validation','mixed_validation'],required=True);args=ap.parse_args();base=ROOT/args.phase;assert not (base/'protocol.json').exists();cases=[]
    count=96 if args.phase=='loaded_validation' else 12;start=72001 if count==96 else 73001
    for i in range(count):
        sc=task(start+i,'heavy' if count==96 else ['nominal','obstacle','heavy'][i//4])
        delay,floor=([.7,.75,.8,.85][i%4],[.030,.035,.040][i//4%3]) if count==96 else [(.2,.030),(.55,.030),(.6,.035),(.8,.040)][i%4]
        sc['settings'].update(packet_delay=delay,packet_ttl=3.,radio_range=50.);sc.update(support_floor=floor,release_deadline=28.,certificate_budget_s=.1);cases.append(sc)
    protocol=dict(cases=cases,methods=METHODS,sources=sources(),python=platform.python_version(),packages={k:importlib.metadata.version(k) for k in ['numpy','scipy']},
        population='96 loaded worlds:8 fixed replicates of4 delay levels*3 floor levels, seeded state/load/power/terrain/candidates. No results selected away.' if count==96 else '12 mixed regression worlds:3 families*4 legacy regimes. Separate from primary loaded population.',
        primary='Loaded96 complete task vs strengthened independent-edge and old shared-Taylor arms; paired exact two-sided discordant-binomial tests with Holm correction across2 comparisons. Required:more completions,adjustedp<.05,no monitored constraint violation,all accepted certificates and actual departure+8s settling independently audited. No fixed-N early stop. Mixed12 is separate regression evidence.',
        equality='SAME refined reachable boxes,role-aware old/new/full proof subgraphs,identical vectorized strong edge optimization with ball and scalar search starts, identical shared-proof preconditioning for both shared arms,100ms TOTAL actual watchdog,nominal candidate/path,plant,information,network,controller and28s deadline. Only shared geometry certificate differs; edge arm has none. Method order rotated by seed.',
        limits='Conditional real-arithmetic enclosures;50ms recorded physics+100ms accepted holds,not validated interval ODE or continuous safety theorem. Fixed simulation clock;CPU budget affects acceptance,not extra physical time. No hardware/global novelty guarantee.')
    save(base/'protocol.json',protocol)
    for name in protocol['sources']:
        p=base/'source_snapshot'/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((ROOT/name).read_bytes())
    rows=[];begin=time.perf_counter()
    for sc in cases:
        assert sources()==protocol['sources'],'Frozen source changed'
        k=sc['seed']%3;order=METHODS[k:]+METHODS[:k];rows+=pair(sc,base,order)
        save(base/'aggregate.json',dict(complete=False,results=rows,elapsed_s=time.perf_counter()-begin))
    save(base/'aggregate.json',dict(complete=True,results=rows,elapsed_s=time.perf_counter()-begin))

if __name__=='__main__':main()
