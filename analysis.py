"""Descriptive paired results, uncertainty, CSV and paper figure exports."""
import csv,json
import numpy as np
from scipy.stats import binomtest
from plant_native_v2 import ROOT
from core import save
METHODS=['role_edge','role_taylor','role_minorant'];LABELS=['Edge','Shared Taylor','Shared minorant']
def analyze(base):
    raw=json.loads((base/'aggregate.json').read_text('utf8'));aud=json.loads((base/'audit.json').read_text('utf8'));assert raw['complete'] and aud['complete']
    audited={(r['seed'],r['method']):r for r in aud['rows']};rows=[]
    for r in raw['results']:
        z=dict(r);z['qualified_success']=audited[r['seed'],r['mode']]['native']['qualified_success'];z['physical_departure_s']=audited[r['seed'],r['mode']]['native']['physical_departure_s'];rows.append(z)
    methods={}
    for m in METHODS:
        rr=[r for r in rows if r['mode']==m];n=len(rr);k=sum(r['qualified_success'] for r in rr);ci=binomtest(k,n).proportion_ci(confidence_level=.95,method='exact');qs=[]
        for r in rr:qs+=json.loads((base/str(r['seed'])/m/'gate_queries.json').read_text('utf8'))
        methods[m]=dict(worlds=n,completed=k,success_fraction=k/n,success_interval95=[ci.low,ci.high],releases=sum(r['release_time'] is not None for r in rr),
            constraint_violating_runs=sum(any(r['violations'].values()) or any(r['native_microstep_violations'].values()) for r in rr),
            post_selection_task_failure=sum(r['admission_declared'] and not r['qualified_success'] for r in rr),
            acceleration_assumption_failed_runs=sum(not r['conditional_acceleration_assumption_observed'] for r in rr),
            queries=len(qs),accepted=sum(q['certified'] for q in qs),late_results=sum(q['overrun'] for q in qs),
            query_wall_ms_median=float(np.median([q['wall_s']*1000 for q in qs])) if qs else None,
            query_wall_ms_p95=float(np.percentile([q['wall_s']*1000 for q in qs],95)) if qs else None,
            median_release_s=float(np.median([r['release_time'] for r in rr if r['release_time'] is not None])) if any(r['release_time'] is not None for r in rr) else None,
            max_after_release_error_m=max([r['max_post_error'] for r in rr if r['release_time'] is not None],default=None))
    pairs=[]
    for baseline in METHODS[:2]:
        a={r['seed']:r for r in rows if r['mode']=='role_minorant'};b={r['seed']:r for r in rows if r['mode']==baseline}
        wins=sum(a[s]['qualified_success'] and not b[s]['qualified_success'] for s in a);loss=sum(b[s]['qualified_success'] and not a[s]['qualified_success'] for s in a);n=wins+loss
        pairs.append(dict(baseline=baseline,wins=wins,losses=loss,ties=len(a)-n,raw_p=binomtest(wins,n,.5).pvalue if n else 1.,interpretation='Unadjusted descriptive exact paired test; main contact study is a small portability supplement.'))
    order=sorted(range(len(pairs)),key=lambda j:pairs[j]['raw_p']);previous=0.
    for rank,j in enumerate(order):previous=max(previous,min(1.,(len(pairs)-rank)*pairs[j]['raw_p']));pairs[j]['holm_p']=previous
    summary=dict(complete=True,methods=methods,pairs=pairs,rows=rows,accepted_proofs=aud['accepted_proofs'],audited_matrices=aud['independently_checked_matrices'],
        native_steps=sum(r['actual_dynamics_steps'] for r in rows),scope='Qualified full-task outcomes, all worlds retained. Contact results independent of earlier96-world study.')
    save(base/'analysis.json',summary)
    fields=['seed','family','mode','qualified_success','sampled_task_success','success','status','release_time','physical_departure_s','min_support','min_clearance','min_hazard_gap','max_formation_error','max_post_error','peak_ground_acceleration','conditional_acceleration_assumption_observed','queries','accepted_queries','budget_overruns']
    with (base/'results.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(rows)
    return summary
def figures(summary):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=ROOT/'figures';out.mkdir(exist_ok=True);plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none'})
    def write(fig,name):
        for ext in ['pdf','svg','png']:fig.savefig(out/f'{name}.{ext}',bbox_inches='tight',dpi=180)
        plt.close(fig)
    m=summary['methods'];fig,ax=plt.subplots(figsize=(6,3.7));k=[m[x]['completed'] for x in METHODS];n=m[METHODS[0]]['worlds'];bars=ax.bar(LABELS,k,color=['#668da4','#bc788d','#dd9f35'])
    for bar,v in zip(bars,k):ax.text(bar.get_x()+bar.get_width()/2,v+.15,f'{v}/{n}',ha='center')
    ax.set_ylim(0,n+2);ax.set_ylabel('Qualified complete tasks');ax.set_title('MuJoCo contact-plant portability; fresh paired worlds');write(fig,'contact_completion')
    primary=next((r['seed'] for r in summary['rows'] if r['mode']=='role_minorant' and r['qualified_success']),summary['rows'][0]['seed'])
    fig,axes=plt.subplots(3,1,figsize=(7,7),sharex=True)
    for method,label in zip(METHODS,LABELS):
        with np.load(ROOT/f'contact_validation_v2/{primary}/{method}/trajectory.npz') as z:
            axes[0].plot(z['time'],z['alpha'],label=label);axes[1].plot(z['time'],z['support'],label=label);axes[2].plot(z['time'],z['formation_error'],label=label)
    axes[0].set_ylabel('New-edge weight');axes[1].set_ylabel('Retained support');axes[2].set_ylabel('Retained error (m)');axes[2].set_xlabel('Simulation time (s)');axes[1].axhline(.02,color='k',ls='--',lw=.8);axes[0].legend(loc='lower right');fig.suptitle(f'Native closed-loop state measurements: world {primary}');write(fig,'contact_handoff')
    f=ROOT/f'contact_validation_v2/{primary}/role_minorant';sc=json.loads((f/'scenario.json').read_text('utf8'));r=next(r for r in summary['rows'] if r['seed']==primary and r['mode']=='role_minorant');candidate=r['candidate']
    with np.load(f/'mujoco_telemetry.npz') as z:
        fig,axes=plt.subplots(3,1,figsize=(7,7),sharex=True);axes[0].plot(z['time'],z['power'][:,candidate]);axes[0].axhline(sc['vehicle']['power'],color='k',ls='--');axes[0].set_ylabel('Shaft power (W)')
        axes[1].plot(z['time'],z['wheel_angles'][:,candidate,0]*180/np.pi,label='Front left');axes[1].plot(z['time'],z['wheel_angles'][:,candidate,1]*180/np.pi,label='Front right');axes[1].axhline(32,color='k',ls='--');axes[1].axhline(-32,color='k',ls='--');axes[1].set_ylabel('Front angles (deg)');axes[1].legend(loc='upper right')
        axes[2].plot(z['time'],z['lateral'][:,candidate]);axes[2].axhline(2,color='k',ls='--');axes[2].axhline(-2,color='k',ls='--');axes[2].set_ylabel('Lateral accel. (m/s²)');axes[2].set_xlabel('Simulation time (s)');fig.suptitle(f'Actual native actuators / candidate vehicle {candidate+1}');write(fig,'contact_actuators')
    save(out/'captions.json',dict(contact_completion='Full task completion on twelve fresh native contact worlds. Failures retained; uncertainty and paired tests are in analysis.json.',contact_handoff='Measured connection progress, retained grounded bearing support and retained tracking error. Three-dimensional physical scene; two-dimensional certification.',contact_actuators='Actual wheel joint angles, shaft mechanical power and lateral acceleration. This is not battery total electrical power.',representative_seed=primary))
def main():
    result=analyze(ROOT/'contact_validation_v2');figures(result)
    if (ROOT/'contact_stress/aggregate.json').exists():analyze(ROOT/'contact_stress')
    print(json.dumps(dict(methods=result['methods'],pairs=result['pairs']),indent=2))
if __name__=='__main__':main()
