"""Separate recorded-state audit of the ONE posthoc mechanism illustration."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core import ROOT,save
from audit_closed_loop import audit
from audit import holds

def main():
    base=ROOT/'mechanism_ablation';data=json.loads((base/'results.json').read_text('utf8'));row=data['independent_affine'];f=base/str(row['seed']);layout=base/'audit_layout'/str(row['seed'])/row['mode'];layout.mkdir(parents=True,exist_ok=True)
    # Hard links provide the standard audit layout; original evidence is not
    # rewritten, and no controller/planner is run by this independent audit.
    for path in f.iterdir():
        if path.is_file() and path.suffix in ['.json','.npz']:
            target=layout/path.name
            if not target.exists():target.hardlink_to(path)
    q=audit(row,base/'audit_layout');sc=json.loads((f/'scenario.json').read_text('utf8'));q['holds']=holds(f,sc)
    assert q['monitor_counts_match'] and q['task_contract']['all_match']
    for key in ['position_box_failures','future_packet_failures','actual_support_floor_failures','leased_weight_failures']:assert not q['holds'][key]
    save(base/'audit.json',dict(valid=True,result=q,scope='One posthoc ablation, not an extra validation world.'))
    print('Mechanism recorded-state audit PASS',flush=True)

if __name__=='__main__':main()
