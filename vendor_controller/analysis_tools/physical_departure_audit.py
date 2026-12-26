"""Stricter physical lifecycle check: settling AFTER physical departure."""
import sys,json
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core import ROOT,OFFSETS,reference,save

def main():
    rows=[]
    for phase in ['validation_v2','partition_closed_loop']:
        data=json.loads((ROOT/phase/'aggregate.json').read_text('utf8'));assert data['complete']
        for row in data['results']:
            f=ROOT/phase/str(row['seed'])/row['mode'];sc=json.loads((f/'scenario.json').read_text('utf8'))
            with np.load(f/'physics_trace.npz') as z:ts=z['time'];s=z['state'];w=z['weights']
            ref=np.asarray([reference(sc,t)[0] for t in ts]);dep=None;hold=0.;peak=None
            if row['release_time'] is not None:
                ids=np.flatnonzero((ts>=row['release_time'])&(abs(s[:,5,1]-ref[:,1])>14)&(w[:,5].sum(axis=-1)<1e-10))
                if len(ids):
                    first=int(ids[0]);dep=float(ts[first]);plan=json.loads((f/'plan.json').read_text('utf8'))['plan'];ids=np.arange(first,len(ts))
                    error=np.maximum(np.linalg.norm(s[ids][:,[2,3,4],:2]-ref[ids,None,:]-OFFSETS[[2,3,4]],axis=-1).max(axis=1),np.linalg.norm(s[ids,row['candidate'],:2]-ref[ids]-plan['slot'],axis=-1));peak=float(error.max())
                    for okay in error<=sc['position_tolerance']:hold=hold+sc['settings']['dt'] if okay else 0.
            strict=bool(row['success'] and dep is not None and hold>=sc['post_hold'])
            assert not row['success'] or strict,(row['seed'],row['mode'],'Insufficient settling after physical departure')
            rows.append(dict(seed=row['seed'],mode=row['mode'],release_s=row['release_time'],physical_departure_s=dep,
                settled_after_physical_departure_s=hold,post_departure_peak_error_m=peak,original_complete=row['success'],strict_complete=strict))
    save(ROOT/'physical_departure_audit.json',dict(complete=True,rows=rows,
        scope='All60 recorded50ms traces. Extra audit beyond frozen contract: every reported complete task also has8s stable position AFTER actual physical departure.28s deadline remains the declared release deadline; physical departure timestamp reported separately. No change to original counts.'))
    print('All completed tasks also settle after physical departure PASS',flush=True)

if __name__=='__main__':main()
