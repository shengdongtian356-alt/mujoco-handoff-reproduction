"""Clean-directory source smoke, ONE physical repeat, not another holdout."""
import sys,json,shutil,hashlib,subprocess
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core import ROOT,save

ENTRY='''import sys,json,copy
from pathlib import Path
import experiment
from benefit_pilots import BoxGate
from core import ROOT,save
from audit_closed_loop import audit
from audit import holds
base=ROOT.parent/'results';seed=43003;folder=base/str(seed)/'hybrid'
sc=json.loads((ROOT/'scenario.json').read_text('utf8'));ds=json.loads((ROOT/'decisions.json').read_text('utf8'))
first=min(d['time'] for d in ds if d['chosen'] is not None and d['cpu']<=sc['planning_budget'])
def replay(sc,t,belief,known,p,road,only=None):
    d=next((d for d in ds if d['time']<=first and abs(d['time']-t)<1e-8),None)
    if d is None:return None,dict(time=t,records=[],known=sorted(known),cpu=0.,chosen=None)
    c=d['chosen'];q=None
    if c is not None:q=c if 'path' in c else next(r for r in d['records'] if r.get('candidate')==c['candidate'] and r.get('anchors')==c['anchors'] and r.get('slot')==c['slot'] and abs(r.get('cost',1e10)-c['cost'])<1e-7)
    return copy.deepcopy(q),copy.deepcopy(d)
gate=BoxGate(folder,'hybrid');experiment.choose=replay;experiment.transfer_rate=gate
row=experiment.run(sc,folder,mode='guarded');row.update(mode='hybrid',group='clean_directory_smoke',queries=len(gate.logs));save(folder/'gate_queries.json',gate.logs);save(folder/'summary.json',row)
q=audit(row,base);q['holds']=holds(folder,sc)
assert q['monitor_counts_match'] and q['task_contract']['all_match'] and row['success'] and not any(row['violations'].values())
for key in ['position_box_failures','future_packet_failures','actual_support_floor_failures','leased_weight_failures']:assert not q['holds'][key]
save(base/'audit.json',q);save(base/'summary.json',dict(valid=True,result=row,scope='Single posthoc clean-directory repeat using saved causal nominal proposal, not additional population evidence.'))
print('Clean physical smoke PASS; release',row['release_time'],flush=True)
'''

def main():
    base=ROOT/'smoke_run';src=base/'source';assert not src.exists()
    snapshot=ROOT/'validation_v2/source_snapshot';shutil.copytree(snapshot,src)
    shutil.copytree(ROOT/'references',src/'references',ignore=shutil.ignore_patterns('__pycache__'))
    for name in ['audit.py','residual_recheck.py']:shutil.copyfile(ROOT/'analysis_tools'/name,src/name)
    donor=ROOT/'validation_v2/43003/root'
    for name in ['scenario.json','decisions.json']:shutil.copyfile(donor/name,src/name)
    (src/'smoke_entry.py').write_text(ENTRY,encoding='utf8')
    # Copied audit.py expects top-level root; in this clean directory its
    # parents[1] path is harmless because cwd contains the actual copied core.
    save(base/'protocol.json',dict(source='Exact original frozen controller snapshot',
        snapshot_hashes={str(p.relative_to(snapshot)):hashlib.sha256(p.read_bytes()).hexdigest() for p in snapshot.rglob('*.py')},
        selection='Posthoc documented representative43003; no new holdout',isolated_directory=str(src)))
    subprocess.run([sys.executable,str(src/'smoke_entry.py')],cwd=src,check=True)

if __name__=='__main__':main()
