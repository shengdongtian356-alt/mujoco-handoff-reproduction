"""Extra strong comparator, declared AFTER the frozen four-method batch.

All12 original worlds are rerun; results are exploratory, never retroactively
represented as a fifth preregistered method. Same saved common proposal and
all accepted holds are independently audited.
"""
import sys,json,copy,time,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core import ROOT,save
import experiment,benefit_pilots
from benefit_pilots import BoxGate
from matrix_cube import warmup
from online_mc_hierarchy import verify,audit_cover
from audit import holds
from audit_closed_loop import audit

def run():
    base=ROOT/'partition_closed_loop';assert not (base/'protocol.json').exists()
    data=json.loads((ROOT/'validation_v2/aggregate.json').read_text('utf8'));assert data['complete']
    originals=[r for r in data['results'] if r['mode']=='root']
    files=list(ROOT.glob('*.py'))+list((ROOT/'plant').glob('*.py'))+list((ROOT/'analysis_tools').glob('*.py'))
    save(base/'protocol.json',dict(worlds=[r['seed'] for r in originals],budget_s=.1,
        scope='Exploratory stronger-comparator extension declared after original four-method outcomes. All12 worlds; same saved causal proposal. No new independent population sample and no retroactive preregistration.',
        source_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        baseline='Eq7 matrix cube with exact shared-coordinate-box subdivision, root warm front and expensive root fallback identical to main methods'))
    warmup();results=[]
    original_sdp=benefit_pilots.sdp
    for row in originals:
        donor=ROOT/'validation_v2'/str(row['seed'])/'root';sc=json.loads((donor/'scenario.json').read_text('utf8'));ds=json.loads((donor/'decisions.json').read_text('utf8'))
        valid=[d['time'] for d in ds if d['chosen'] is not None and d['cpu']<=sc['planning_budget']];first=min(valid) if valid else float('inf')
        def replay(sc,t,belief,known,p,road,only=None):
            d=next((d for d in ds if d['time']<=first and abs(d['time']-t)<1e-8),None)
            if d is None:return None,dict(time=t,records=[],known=sorted(known),cpu=0.,chosen=None)
            chosen=d['chosen'];proposal=None
            if chosen is not None:proposal=chosen if 'path' in chosen else next(r for r in d['records'] if r.get('candidate')==chosen['candidate'] and r.get('anchors')==chosen['anchors'] and r.get('slot')==chosen['slot'] and abs(r.get('cost',1e10)-chosen['cost'])<1e-7)
            return copy.deepcopy(proposal),copy.deepcopy(d)
        folder=base/str(row['seed'])/'sdp_partition';gate=BoxGate(folder,'sdp_hybrid')
        oldchoose,oldrate=experiment.choose,experiment.transfer_rate
        experiment.choose=replay;experiment.transfer_rate=gate;benefit_pilots.sdp=lambda c,time_limit:verify(c,time_limit)
        try:r=experiment.run(sc,folder,mode='guarded')
        finally:experiment.choose=oldchoose;experiment.transfer_rate=oldrate;benefit_pilots.sdp=original_sdp
        r.update(mode='sdp_partition',group=base.name,queries=len(gate.logs),certified_queries=sum(q['certified'] for q in gate.logs),budget_overruns=sum(q['overrun'] for q in gate.logs))
        save(folder/'gate_queries.json',gate.logs);save(folder/'summary.json',r);results.append(r);save(base/'aggregate.json',dict(complete=False,results=results))
        print(row['seed'],'strong partition success',r['success'],'release',r['release_time'],'overruns',r['budget_overruns'],flush=True)
    save(base/'aggregate.json',dict(complete=True,results=results))
    # Audits happen after timing, to avoid competing with controller workload.
    checks=[]
    for r in results:
        f=base/str(r['seed'])/r['mode'];sc=json.loads((f/'scenario.json').read_text('utf8'));q=audit(r,base);q['holds']=holds(f,sc)
        assert q['monitor_counts_match'] and q['task_contract']['all_match']
        for key in ['position_box_failures','future_packet_failures','actual_support_floor_failures','leased_weight_failures']:assert not q['holds'][key]
        proofs=[]
        for item in json.loads((f/'gate_queries.json').read_text('utf8')):
            if item['certified'] and item['recovered_root']:
                p=json.loads((f/item['box_proof']).read_text('utf8'));proofs.append(audit_cover(p['case'],p['result']))
        q['partition_cover_proofs']=proofs;checks.append(q)
    save(base/'audit.json',dict(complete=True,rows=checks));print('Partition extension',sum(r['success'] for r in results),'/12; audits PASS',flush=True)

if __name__=='__main__':run()
