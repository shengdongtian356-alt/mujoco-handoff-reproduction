"""Independent physical reconstruction and applied-hold certificate audit."""
import json
import numpy as np
from core import ROOT,save,Vehicle,Settings,Road,reference
from audit_closed_loop import audit,independent_certificate_margin
from exact_audit import check

def audit_holds(folder,row):
    sc=json.loads((folder/'scenario.json').read_text('utf8'));cfg=Settings(**sc['settings'])
    trace=np.load(folder/'physics_trace.npz');times=trace['time'];states=trace['state'];weights=trace['weights']
    entries=json.loads((folder/'transfer_filter.json').read_text('utf8'))
    commits={z['time']:z for z in entries if z.get('type')=='commit_revalidation'}
    checks=[];proofs={}
    for t,z in commits.items():
        if 'centers' not in z:continue
        valid=z.get('interval',{}).get('feasible',False);kind='root';case=None
        if 'coupled_proof' in z:
            key=z['coupled_proof'];q=json.loads((folder/key).read_text('utf8'));case=q['case'];kind='coupled'
            if key not in proofs:proofs[key]=check(case,q['result'])
            valid=proofs[key]['valid']
            assert np.allclose(np.array(case['x'])[z['certificate_nodes']],z['centers'],rtol=0,atol=0)
            assert np.array_equal(case['radii'],z['radii'])
            ends=case['ends']
        elif valid:
            ends=[z['interval']['lower'],z['interval']['upper']]
            margins=[independent_certificate_margin(z,a,row['candidate'],row['anchors'],sc['support_floor']+.002) for a in ends]
            valid=min(margins)>=-2e-9
        if not valid:continue
        assert ends[0]-1e-9<=z['applied']<=ends[1]+1e-9
        nodes=z['certificate_nodes'];r=np.array(z['radii'])[nodes];c=np.array(z['centers']);feed=reference(sc,t)[1]
        ids=np.flatnonzero((times>=t-1e-8)&(times<=t+cfg.control_dt+1e-8))
        e=np.linalg.norm(states[ids][:,nodes,:2]-(times[ids]-t)[:,None,None]*feed-c[None],axis=-1)-r
        # No certificate is inferred from a stopped alpha or failed search.
        needed={tuple(x) for x in z['leased_edges']};edge_fail=0
        for i,j in needed:
            if i not in nodes or j not in nodes:continue
            a=z['applied'];required=1. if (i,j) in [(0,1),(0,2),(0,3),(1,2),(1,3),(2,3),(2,4)] else 1-a if (i,j) in [(2,5),(3,5),(4,5)] else a if (row['candidate'] in [i,j] and (j if i==row['candidate'] else i) in row['anchors']) else 0.
            held=np.flatnonzero((times>=t-1e-8)&(times<t+cfg.control_dt-1e-8))
            edge_fail+=int(np.any(weights[held,i,j]<required-1e-9))
        checks.append(dict(time=t,kind=kind,max_enclosure_excess=float(e.max(initial=0)),edge_failures=edge_fail))
    return dict(certified_commit_holds=len(checks),coupled_commit_holds=sum(z['kind']=='coupled' for z in checks),
        max_sampled_enclosure_excess=max((z['max_enclosure_excess'] for z in checks),default=0.),
        sampled_enclosure_failed_holds=sum(z['max_enclosure_excess']>1e-8 for z in checks),
        leased_edge_failed_holds=sum(z['edge_failures']>0 for z in checks),exact_rechecked_proofs=len(proofs),
        scope='Conditional geometric proof; enclosure inclusion and actual edge availability checked at saved50ms samples, not a continuous physical proof.')

def main():
    data=json.loads((ROOT/'validation/aggregate.json').read_text('utf8'));assert data['complete'];rows=data['results'];checks=[]
    for row in rows:
        q=audit(row,ROOT/'validation');q['hold_certificates']=audit_holds(ROOT/'validation'/str(row['seed'])/row['mode'],row)
        checks.append(q);print(row['seed'],row['mode'],q['monitor_counts_match'],q['hold_certificates']['sampled_enclosure_failed_holds'],flush=True)
    summary=dict(executions=len(checks),all_monitor_counts_match=all(q['monitor_counts_match'] for q in checks),
        all_peak_errors_match=all(q['peak_error_match'] for q in checks),
        max_support_reconstruction_error=max(q['support_reconstruction_max_error'] for q in checks),
        max_power_reconstruction_error=max(q['power_reconstruction_max_error'] for q in checks),
        hold_certificates=sum(q['hold_certificates']['certified_commit_holds'] for q in checks),
        coupled_commit_holds=sum(q['hold_certificates']['coupled_commit_holds'] for q in checks),
        enclosure_failed_holds=sum(q['hold_certificates']['sampled_enclosure_failed_holds'] for q in checks),
        leased_edge_failed_holds=sum(q['hold_certificates']['leased_edge_failed_holds'] for q in checks),
        max_enclosure_excess=max(q['hold_certificates']['max_sampled_enclosure_excess'] for q in checks))
    save(ROOT/'audit.json',dict(summary=summary,checks=checks));print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main()
