"""Check batch audit against the independent scalar reference, including boundaries."""
from pathlib import Path
import json,numpy as np
from final_rigidity_audit import grounded,grounded_batch
ROOT=Path(__file__).resolve().parents[1]

def main():
    rng=np.random.default_rng(41006);n=160
    x=rng.normal(size=(n,12,2));w=rng.uniform(-.1,1.,size=(n,12,12));w=(w+np.swapaxes(w,1,2))/2
    x[0,3]=x[0,2];w[0,2,3]=w[0,3,2]=0.
    x[1,3]=x[1,2];w[1,2,3]=w[1,3,2]=1.
    maximum=0.;real_checks=0
    for candidate in [6,7,8,9]:
        fast=grounded_batch(x,w,candidate);slow=np.asarray([grounded(a,b,candidate) for a,b in zip(x,w)])
        err=float(np.max(abs(fast-slow)));assert err<1e-11;maximum=max(maximum,err)
    for mode in ['role_edge','role_taylor','role_minorant']:
        folder=ROOT/'loaded_validation/72001'/mode;summary=json.loads((folder/'summary.json').read_text('utf8'))
        with np.load(folder/'physics_trace.npz') as z:
            ids=np.flatnonzero(z['time']>=summary['release_time'])[::50]
            states=z['state'][ids,:,:2];weights=z['weights'][ids]
        fast=grounded_batch(states,weights,summary['candidate'])
        slow=np.asarray([grounded(a,b,summary['candidate']) for a,b in zip(states,weights)])
        err=float(np.max(abs(fast-slow)));assert err<1e-11;maximum=max(maximum,err);real_checks+=len(ids)
    result=dict(valid=True,random_cases=4*n,real_samples=real_checks,max_absolute_eigenvalue_difference=maximum,
        scope='Independent scalar incidence assembly vs batch assembly, all four candidate IDs and active/inactive coincident endpoints. The final audit checks EVERY50ms post-release sample, not only the crosscheck subset.')
    (ROOT/'structural_batch_check.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print('STRUCTURAL BATCH CHECK PASS',4*n,real_checks,maximum,flush=True)

if __name__=='__main__':main()
