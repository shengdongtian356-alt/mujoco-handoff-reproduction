"""Byte-level frozen inputs and common causal proposal checks."""
import sys,json,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core import ROOT,save

def main():
    checked={}
    for name,key in [('validation_v2','sources'),('strong_geometry','scripts'),('partition_closed_loop','source_hashes')]:
        phase=ROOT/name;p=json.loads((phase/'protocol.json').read_text('utf8'))
        for file,sha in p[key].items():assert hashlib.sha256((phase/'source_snapshot'/file).read_bytes()).hexdigest()==sha,(name,file)
        checked[name]=len(p[key])
    g=ROOT/'strong_geometry';p=json.loads((g/'protocol.json').read_text('utf8'));assert hashlib.sha256((g/'cases.json').read_bytes()).hexdigest()==p['cases_sha256']
    cases={c['id']:c for c in json.loads((g/'cases.json').read_text('utf8'))}
    for file in (g/'proofs').glob('*.json'):
        c=json.loads(file.read_text('utf8'))['case'];assert c==cases[c['id']],file.name
    a=json.loads((ROOT/'validation_v2/aggregate.json').read_text('utf8'));assert a['complete'];rs=a['results'];seeds=sorted({r['seed'] for r in rs})
    extension=json.loads((ROOT/'partition_closed_loop/aggregate.json').read_text('utf8'));assert extension['complete']
    rs+=extension['results'];by={(r['seed'],r['mode']):r for r in rs}
    proposals=[]
    for seed in seeds:
        modes=['root','box','sdp_hybrid','hybrid','sdp_partition'];match=[(by[seed,m]['candidate'],by[seed,m]['anchors']) for m in modes];assert all(x==match[0] for x in match)
        selected=[]
        for mode in modes:
            base=ROOT/('partition_closed_loop' if mode=='sdp_partition' else 'validation_v2')/str(seed)/mode
            ds=json.loads((base/'decisions.json').read_text('utf8'));sc=json.loads((base/'scenario.json').read_text('utf8'))
            valid=[d for d in ds if d['chosen'] is not None and d['cpu']<=sc['planning_budget']]
            if valid:
                d=valid[0];c=d['chosen'];q=c if 'path' in c else next(r for r in d['records'] if r.get('candidate')==c['candidate'] and r.get('anchors')==c['anchors'] and r.get('slot')==c['slot'] and abs(r.get('cost',1e10)-c['cost'])<1e-7)
                selected.append(dict(time=d['time'],candidate=q['candidate'],anchors=q['anchors'],slot=q['slot'],path=q['path']))
            else:selected.append(None)
        assert all(q==selected[0] for q in selected),(seed,'Different proposals')
        proposals.append(dict(seed=seed,identical_proposal=True,candidate=match[0][0]))
    save(ROOT/'integrity.json',dict(valid=True,frozen_source_files=checked,static_cases_identical_across_methods=True,physical_worlds=proposals))
    print('Frozen sources, original cases and all5 causal proposals PASS',flush=True)

if __name__=='__main__':main()
