import json,html,re,platform,hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from core import ROOT,save,Vehicle,Road

def load(name):return json.loads((ROOT/name).read_text('utf8'))

def main():
    geom=load('geometry_holdout/results.json');runs=load('validation/aggregate.json');audit=load('audit.json')
    assert geom['complete'] and runs['complete'];assert audit['summary']['all_monitor_counts_match']
    g=geom['summary'];rows=runs['results'];root=[q for q in rows if q['mode']=='root'];coupled=[q for q in rows if q['mode']=='coupled']
    metrics=dict(root_success=sum(q['success'] for q in root),coupled_success=sum(q['success'] for q in coupled),
        root_fa=sum(q['false_accept'] for q in root),coupled_fa=sum(q['false_accept'] for q in coupled),
        queries=sum(q.get('coupled_queries',0) for q in coupled),recovered=sum(q.get('recovered_queries',0) for q in coupled),
        overruns=sum(q.get('certificate_overruns',0) for q in coupled),worlds=len(root),
        root_pass=g['directional']['root_PASS'],generic_pass=g['generic']['PASS'],coupled_pass=g['directional']['PASS'],
        extra_over_root=g['directional']['PASS']-g['directional']['root_PASS'],extra_over_generic=g['paired']['directional_only'],
        physics_executions=len(rows),exact_PASS_certificates=g['generic']['PASS']+g['directional']['PASS'])
    metrics['same_state_trajectories']=True
    for r in root:
        seed=r['seed'];a=np.load(ROOT/'validation'/str(seed)/'root/physics_trace.npz');b=np.load(ROOT/'validation'/str(seed)/'coupled/physics_trace.npz')
        metrics['same_state_trajectories'] &= bool(np.array_equal(a['state'],b['state']) and np.array_equal(a['weights'],b['weights']))
    save(ROOT/'study_summary.json',dict(metrics=metrics,geometry=g,physical_audit=audit['summary']))
    figs=ROOT/'figures';figs.mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150})
    fig,axs=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
    names=['Unsplit directional','Generic norm + cover','Directional + cover'];counts=[metrics['root_pass'],metrics['generic_pass'],metrics['coupled_pass']]
    bars=axs[0].bar(range(3),counts,color=['#8899a6','#7294b3','#267e7f'])
    axs[0].set_ylim(0,48);axs[0].set_xticks(range(3),names,rotation=12);axs[0].set_ylabel('Exactly checked PASS / 48')
    for bar,c in zip(bars,counts):axs[0].text(bar.get_x()+bar.get_width()/2,c+.5,str(c),ha='center',fontweight='bold')
    q0=[r['results']['generic']['cells'] for r in geom['rows']];q1=[r['results']['directional']['cells'] for r in geom['rows']]
    axs[1].scatter(q0,q1,s=22,c=['#c06148' if r['family']=='boundary' else '#287d80' for r in geom['rows']],alpha=.8)
    axs[1].plot([1,2047],[1,2047],ls='--',color='#999');axs[1].set_xscale('log');axs[1].set_yscale('log')
    axs[1].set_xlabel('Generic tested cells');axs[1].set_ylabel('Directional tested cells');axs[1].set_title('Same domains and soft search budgets')
    for ext in ['png','pdf']:fig.savefig(figs/f'verification_results.{ext}')
    plt.close(fig)
    representative=next(q for q in coupled if q['seed']==37003)
    folder=ROOT/'validation'/str(representative['seed'])/'coupled';sc=load(folder.relative_to(ROOT).as_posix()+'/scenario.json')
    trajectory=np.load(folder/'trajectory.npz');release=representative['release_time'];k=representative['candidate']
    fig,axs=plt.subplots(1,3,figsize=(12,3.5),layout='constrained')
    colors=['#3076a4' if i<2 else '#7a4daa' if i==5 else '#c57a30' if i==k else '#277b79' if i<5 else '#a0a5ad' for i in range(12)]
    for i in range(12):
        xy=trajectory['state'][:,i,:2];axs[0].plot(xy[:,0],xy[:,1],color=colors[i],lw=1.2)
        axs[0].text(xy[-1,0],xy[-1,1],str(i+1),fontsize=8,color=colors[i])
    for h in sc['terrain']['hazards']:axs[0].add_patch(plt.Circle((h['x'],h['y']),h['radius'],color='#bd6253',alpha=.5))
    axs[0].set_xlabel('x (m)');axs[0].set_ylabel('y (m)');axs[0].set_title('Actual paths: replacement and departure');axs[0].set_aspect('equal','datalim')
    for mode,style in [('root','-'),('coupled','--')]:
        z=np.load(ROOT/'validation'/str(representative['seed'])/mode/'trajectory.npz')
        axs[1].plot(z['time'],z['alpha'],style,label=mode,lw=1.5)
    axs[1].axvline(release,color='#7a4daa',ls=':');axs[1].set_xlabel('Time (s)');axs[1].set_ylabel('Connection progress');axs[1].legend();axs[1].set_title('Equal progress: no added online benefit')
    axs[2].plot(trajectory['time'],trajectory['support'],color='#277b79');axs[2].axhline(sc['support_floor'],ls='--',color='#bd6253')
    axs[2].axvline(release,color='#7a4daa',ls=':');axs[2].set_xlabel('Time (s)');axs[2].set_ylabel('Retained support');axs[2].set_title('Actual support and required floor')
    for ext in ['png','pdf']:fig.savefig(figs/f'vehicle_handoff.{ext}')
    plt.close(fig)
    geometry_table='| Certificate | PASS | FAIL | UNKNOWN / not certified |\n|---|---:|---:|---:|\n'
    geometry_table+=f"| Unsplit directional root | {metrics['root_pass']} | Not separately classified | {48-metrics['root_pass']} |\n"
    for key,label in [('generic','Generic position cover + norm bound'),('directional','Position cover + directional bound')]:
        z=g[key];geometry_table+=f"| {label} | {z['PASS']} | {z['FAIL']} | {z['UNKNOWN']} |\n"
    vehicle_table='| World | Family | Root completed / release(s) | Coupled completed / release(s) |\n|---|---|---|---|\n'
    for a,b in zip(root,coupled):
        render=lambda q:f"{'yes' if q['success'] else 'no'} / {q['release_time'] if q['release_time'] is not None else 'none'}"
        vehicle_table+=f"| {a['seed']} | {a['family']} | {render(a)} | {render(b)} |\n"
    interpretation='The complete state and weight traces are identical in this fresh physical study. Both maneuver worlds have no accepted shared proposal; neither is discarded. The shared selector uses the root certificate, so this experiment isolates recovery after a common proposal and does not test a new coupled-certificate candidate-selection policy.'
    a=audit['summary'];audit_text=f"All{a['executions']} monitor reconstructions agree, covering{a['hold_certificates']} certified commit holds. No sampled enclosure or leased-edge hold failures are found. Maximum support reconstruction error is{a['max_support_reconstruction_error']:.3g}; maximum power reconstruction error is{a['max_power_reconstruction_error']:.3g}W."
    substitutions=dict(ROOT_SUCCESS=metrics['root_success'],COUPLED_SUCCESS=metrics['coupled_success'],ROOT_FA=metrics['root_fa'],COUPLED_FA=metrics['coupled_fa'],QUERIES=metrics['queries'],RECOVERED=metrics['recovered'],OVERRUNS=metrics['overruns'],GEOMETRY_TABLE=geometry_table,VEHICLE_TABLE=vehicle_table,VEHICLE_INTERPRETATION=interpretation,AUDIT_TEXT=audit_text)
    manuscript=(ROOT/'PAPER_TEMPLATE.md').read_text('utf8')
    for name,value in substitutions.items():manuscript=manuscript.replace(f'@@{name}@@',str(value))
    assert '@@' not in manuscript
    # English readability without changing mathematical code/subscripts.
    parts=re.split(r'(https?://[^\s)]+)',manuscript)
    for i in range(0,len(parts),2):
        parts[i]=re.sub(r'(?<=[A-Za-z])(?=\d)', ' ', parts[i])
        parts[i]=re.sub(r'(?<=\d)(?=[A-Za-z])', ' ', parts[i])
        parts[i]=parts[i].replace('2 D','2D').replace('3 D','3D')
    manuscript=''.join(parts)
    (ROOT/'MANUSCRIPT.md').write_text(manuscript,encoding='utf8')
    p=Vehicle(**sc['vehicle']);road=Road(sc['terrain']);road_x=np.linspace(0,125,126);road_y=np.linspace(-27,27,55);xx,yy=np.meshgrid(road_x,road_y)
    payload=dict(seed=representative['seed'],summary=representative,scenario=sc,time=trajectory['time'].tolist(),
        state=trajectory['state'].tolist(),weights=trajectory['weights'].tolist(),alpha=trajectory['alpha'].tolist(),
        support=trajectory['support'].tolist(),power=trajectory['power'].tolist(),wheel_angles=trajectory['wheel_angles'].tolist(),
        height=trajectory['height'].tolist(),pitch=trajectory['pitch'].tolist(),clearance=trajectory['clearance'].tolist(),
        terrain=dict(x=road_x.tolist(),y=road_y.tolist(),z=road.height(xx,yy).tolist()))
    template=(ROOT/'REPORT_TEMPLATE.html').read_text('utf8')
    world_rows=''.join(f"<tr><td>{q['seed']}</td><td>{q['family']}</td><td>{'完成' if q['success'] else '未完成'}</td><td>{q['release_time'] if q['release_time'] is not None else '无准入方案'}</td></tr>" for q in coupled)
    values=dict(DATA=json.dumps(payload,ensure_ascii=False,separators=(',',':')),ROOT_PASS=metrics['root_pass'],GENERIC_PASS=metrics['generic_pass'],COUPLED_PASS=metrics['coupled_pass'],SUCCESS=metrics['coupled_success'],WORLD_ROWS=world_rows,HOLDS=a['hold_certificates'],EXACT_COUNT=metrics['exact_PASS_certificates'],QUERIES=metrics['queries'])
    for name,value in values.items():template=template.replace(f'@@{name}@@',str(value))
    assert '@@' not in template;(ROOT/'report.html').write_text(template,encoding='utf8')
    save(ROOT/'ENVIRONMENT.json',dict(python=platform.python_version(),platform=platform.platform(),numpy=np.__version__,matplotlib=matplotlib.__version__,
        computation_note='Geometry search alternated method order; concurrent developmental vehicle workload. Physical formal runs sequential. Timing is environment-specific.'))
    print(json.dumps(metrics,indent=2),flush=True)

if __name__=='__main__':main()
