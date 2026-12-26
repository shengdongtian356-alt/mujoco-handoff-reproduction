"""Independent audits and fixed primary decision AFTER all timed executions."""
import sys,json,hashlib,csv,subprocess
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parent))
from core import ROOT,save
from audit_fair_study import audit_phase
from edge_obstruction import obstruction
from role_portfolio import proof_case

METHODS=['role_edge','role_taylor','role_minorant']
def read(p):return json.loads(p.read_text('utf8'))
def primary(rows):
    seeds=sorted({r['seed'] for r in rows});by={(r['seed'],r['mode']):r for r in rows};out=[]
    for baseline in METHODS[:2]:
        wins=sum(by[s,'role_minorant']['success'] and not by[s,baseline]['success'] for s in seeds)
        losses=sum(by[s,baseline]['success'] and not by[s,'role_minorant']['success'] for s in seeds)
        out.append(dict(baseline=baseline,wins=wins,losses=losses,ties=len(seeds)-wins-losses,
            raw_exact_p=float(binomtest(wins,wins+losses,.5).pvalue) if wins+losses else 1.))
    ordered=sorted(out,key=lambda r:r['raw_exact_p']);adjusted=0.
    for i,r in enumerate(ordered):
        adjusted=max(adjusted,min(1.,(len(ordered)-i)*r['raw_exact_p']));r['holm_adjusted_p']=adjusted
        r['significant_more_completed']=r['wins']>r['losses'] and adjusted<.05
    return out

def phase_summary(phase):
    base=ROOT/phase;data=read(base/'aggregate.json');protocol=read(base/'protocol.json');assert data['complete']
    seeds=[c['seed'] for c in protocol['cases']];rows=data['results'];assert len(rows)==len(seeds)*3
    assert {(r['seed'],r['mode']) for r in rows}=={(s,m) for s in seeds for m in METHODS}
    for name,digest in protocol['sources'].items():
        for p in [ROOT/name,base/'source_snapshot'/name]:assert hashlib.sha256(p.read_bytes()).hexdigest()==digest,str(p)
    if not (base/'audit.json').exists() or not read(base/'audit.json')['complete']:audit_phase(phase)
    audit=read(base/'audit.json');assert audit['complete'];methods={}
    for mode in METHODS:
        rs=[r for r in rows if r['mode']==mode];qs=[];cs=[];stage=[]
        for r in rs:
            folder=base/str(r['seed'])/mode;q=read(folder/'gate_queries.json');qs+=q
            for entry in read(folder/'transfer_filter.json'):
                if entry.get('type')=='commit_revalidation' and entry['applied']>entry.get('case',{}).get('ends',[entry['applied']])[0]+1e-10:cs.append(entry)
            stage.extend(z for q0 in q for z in q0.get('role_trace') or [])
        methods[mode]=dict(tasks=len(seeds),completed=sum(r['success'] for r in rs),violating_tasks=sum(any(r['violations'].values()) for r in rs),
            no_common_candidate_tasks=sum(r['candidate'] is None for r in rs),no_release_tasks=sum(r['release_time'] is None for r in rs),
            late_release_tasks=sum(r['release_time'] is not None and r['release_time']>r['deadline'] for r in rs),
            nominal_admission_declared_tasks=sum(r.get('admission_declared',False) for r in rs),nominal_promise_false_accept_tasks=sum(r.get('false_accept',False) for r in rs),
            queries=len(qs),accepted_proposals_and_revalidations=sum(q['certified'] for q in qs),late_queries=sum(q['overrun'] for q in qs),
            median_query_ms=float(np.median([q['wall_s'] for q in qs]))*1000 if qs else None,
            actual_advancing_commits=len(cs),shared_advancing_commits=sum(q.get('recovered_root',False) for q in cs),
            shared_accepted_queries=sum(q['certified'] and q.get('recovered_root',False) for q in qs),
            proof_graph_counts={g:sum(q['certified'] and q.get('proof_graph')==g for q in qs) for g in ['old','new','full']},
            shared_stage_attempts=sum(z['stage']=='shared' for z in stage))
    regimes=[]
    cases={c['seed']:c for c in protocol['cases']}
    keys=sorted({(c['settings']['packet_delay'],c['support_floor']) for c in cases.values()})
    for delay,floor in keys:
        group=[r for r in rows if cases[r['seed']]['settings']['packet_delay']==delay and cases[r['seed']]['support_floor']==floor]
        regimes.append(dict(delay_s=delay,support_floor=floor,worlds=len(group)//3,
            completed={m:sum(r['success'] for r in group if r['mode']==m) for m in METHODS},
            scope='Descriptive by preregistered regime; no additional significance tests.'))
    return dict(complete=True,worlds=len(seeds),methods=methods,paired=primary(rows),regimes=regimes,elapsed_s=data['elapsed_s'],
        audit=dict(accepted_proofs=audit['accepted_proofs'],checked_matrices=audit['independently_checked_matrices']),rows=rows)

def mechanisms(loaded):
    by={(r['seed'],r['mode']):r for r in loaded['rows']};seeds=sorted({r['seed'] for r in loaded['rows']})
    wins=[s for s in seeds if by[s,'role_minorant']['success'] and any(not by[s,m]['success'] for m in METHODS[:2])]
    results=[];chosen=None
    for seed in wins:
        folder=ROOT/'loaded_validation'/str(seed)/'role_minorant';commits=read(folder/'transfer_filter.json')
        eligible=[q for q in commits if q.get('type')=='commit_revalidation' and q.get('certified') and q.get('recovered_root') and q['applied']>q['case']['ends'][0]+1e-10]
        # First actual shared advancement in each winning world, at most12 worlds.
        if not eligible:continue
        q=eligible[0];proof=read(folder/q['box_proof']);certcase=proof_case(proof['case'],proof['result']['proof_mask']);o=obstruction(certcase)
        item=dict(seed=seed,time=q['time'],applied=q['applied'],proof_graph=proof['result']['proof_graph'],proof_path=str((folder/q['box_proof']).relative_to(ROOT)),
            full_actual_case=q['case'],certificate_subgraph_case=certcase,obstruction=o,scope='Posthoc mechanism illustration on the SAME certified subgraph and box: exact all-eta obstruction for this independent-edge family. Other proof subgraphs and other algorithms are not ruled out. Completion comparison remains a separate full controller experiment.')
        results.append(item);save(ROOT/'mechanism_witnesses.json',dict(complete=False,rows=results))
        if o['all_eta_impossible'] and chosen is None:chosen=seed
        if len(results)>=12:break
    if chosen is None:chosen=wins[0] if wins else seeds[0]
    save(ROOT/'mechanism_witnesses.json',dict(complete=True,rows=results,representative_seed=chosen,selection='First strict same-subgraph all-eta witness among first actual shared advancements in sorted primary winning worlds; otherwise first winning world. No development task pooled.'))
    return chosen

def main():
    loaded=phase_summary('loaded_validation');mixed=phase_summary('mixed_validation')
    a=read(ROOT/'mixed_registration.json');p=read(ROOT/'mixed_validation/protocol.json')
    for k in ['sources','methods','cases']:assert a[k]==p[k],k
    safe=all(z['violating_tasks']==0 for phase in [loaded,mixed] for z in phase['methods'].values())
    confirmed=safe and all(q['significant_more_completed'] for q in loaded['paired'])
    representative=mechanisms(loaded)
    summary=dict(complete=True,advantage_confirmed=confirmed,primary='loaded96',loaded=loaded,mixed=mixed,representative_seed=representative,
        decision='FixedN96 paired exact two-sided tests with Holm correction across2 comparisons, more complete tasks, all accepted proofs and actual departure/settling audited, no monitored violations. Mixed12 separate, not pooled.',
        limits='Empirical under declared model/task population/100ms budget, not universal superiority, globally first, hardware validation, or continuous safety.')
    save(ROOT/'confirmation_summary.json',summary)
    subprocess.run([sys.executable,'analysis_tools/statistical_crosscheck.py'],cwd=ROOT,check=True)
    subprocess.run([sys.executable,'analysis_tools/model_use_audit.py'],cwd=ROOT,check=True)
    strong_path=ROOT/'strong_same_input.json'
    if strong_path.exists() and read(strong_path)['complete']:
        assert [(r['seed'],r['time'],r['proof_graph']) for r in read(strong_path)['rows']]==[(r['seed'],r['time'],r['proof_graph']) for r in read(ROOT/'mechanism_witnesses.json')['rows']]
        expected=hashlib.sha256(json.dumps([r['certificate_subgraph_case'] for r in read(ROOT/'mechanism_witnesses.json')['rows']],sort_keys=True,separators=(',',':')).encode()).hexdigest()
        assert read(strong_path)['case_sha256']==expected,'Stale strong same-input replay'
    else:subprocess.run([sys.executable,'analysis_tools/strong_same_input.py'],cwd=ROOT,check=True)
    subprocess.run([sys.executable,'analysis_tools/check_structural_batch.py'],cwd=ROOT,check=True)
    subprocess.run([sys.executable,'analysis_tools/final_rigidity_audit.py'],cwd=ROOT,check=True)
    subprocess.run([sys.executable,'analysis_tools/run_portable_tests.py'],cwd=ROOT,check=True)
    subprocess.run([sys.executable,'analysis_tools/check_revision.py'],cwd=ROOT,check=True)
    with (ROOT/'task_results.csv').open('w',encoding='utf-8-sig',newline='') as f:
        fields=['phase','seed','family','method','success','release_s','physical_departure_s','settled_after_departure_s','queries','overruns'];writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for name,phase in [('loaded_validation',loaded),('mixed_validation',mixed)]:
            dep={(r['seed'],r['mode']):r['departure'] for r in read(ROOT/name/'audit.json')['rows']}
            for r in phase['rows']:writer.writerow(dict(phase=name,seed=r['seed'],family=r['family'],method=r['mode'],success=r['success'],release_s=r['release_time'],queries=r['queries'],overruns=r['budget_overruns'],**dep[r['seed'],r['mode']]))
    subprocess.run([sys.executable,'analysis_tools/build_confirmation_report.py'],cwd=ROOT,check=True)
    python=sys.executable
    subprocess.run([python,'analysis_tools/confirmation_figures.py'],cwd=ROOT,check=True)
    subprocess.run([python,'analysis_tools/qa_confirmation.py'],cwd=ROOT,check=True)
    subprocess.run([python,'analysis_tools/package_confirmation.py'],cwd=ROOT,check=True)
    print(json.dumps({k:v for k,v in summary.items() if k not in ['loaded','mixed']},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
