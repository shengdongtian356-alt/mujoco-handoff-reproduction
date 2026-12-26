import sys,json
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core import ROOT
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'pdf.fonttype':42,'font.size':10,'axes.spines.top':False,'axes.spines.right':False})

def main():
    out=ROOT/'figures';out.mkdir(exist_ok=True);s=json.loads((ROOT/'summary.json').read_text('utf8'))
    names=['root','independent_warm','matrix_cube','matrix_cube_partition','shared_full']
    labs=['Ball/Young','Warm edge/Young','Matrix cube','MC + position cover','Shared + position cover']
    fig,ax=plt.subplots(figsize=(7.4,4.3),layout='constrained')
    for m,label in zip(names,labs):
        d=s['static'][m]['accepted_by_budget'];xx=np.array([float(k)*1000 for k in d]);yy=list(d.values());ax.plot(xx,yy,marker='o',label=label)
    ax.set_xscale('log');ax.set_xticks([25,50,100,250,500,1000,2000],['25','50','100','250','500','1000','2000']);ax.set_ylim(0,49);ax.set_xlabel('Complete checked certificate delivery time (ms)');ax.set_ylabel('Certificates delivered /48 fresh cases');ax.legend(fontsize=8);ax.grid(alpha=.2)
    ax.set_title('Fixed 2s search policies; not retuned for each budget')
    fig.savefig(out/'budget_curve.pdf');fig.savefig(out/'budget_curve.png',dpi=210);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(9,3.9),layout='constrained');labels=['Warm edge/Young','Shared online'];ms=['box_warm','hybrid'];values=[s['closed_loop'][m]['completed'] for m in ms]
    axs[0].bar(labels,values,color=['#438d78','#d29335']);axs[0].set_ylim(0,25);axs[0].set_ylabel('Complete physical handoffs /24')
    for i,v in enumerate(values):axs[0].text(i,v+.3,f'{v}/24',ha='center')
    a=json.loads((ROOT/'fresh_validation/aggregate.json').read_text('utf8'));by={(r['seed'],r['mode']):r for r in a['results']};seeds=sorted({r['seed'] for r in a['results']});seed=next((k for k in seeds if by[k,'box_warm']['success'] and not by[k,'hybrid']['success']),seeds[0])
    for m,label,color in zip(ms,labels,['#438d78','#d29335']):
        with np.load(ROOT/'fresh_validation'/str(seed)/m/'trajectory.npz') as z:axs[1].plot(z['time'],z['alpha'],label=label,color=color)
    axs[1].axvline(28,ls='--',color='#a85555',label='Release deadline');axs[1].set_xlabel('Actual simulation time (s)');axs[1].set_ylabel('Topology progress alpha');axs[1].legend(fontsize=8);axs[1].set_title(f'World {seed}: retained counterexample')
    fig.savefig(out/'closed_loop.pdf');fig.savefig(out/'closed_loop.png',dpi=210);plt.close(fig)
    p=json.loads((ROOT/'structural_proof/geometry_44046.json').read_text('utf8'));fig,ax=plt.subplots(figsize=(6.6,3.8),layout='constrained')
    vals=[p['obstruction']['float_upper'],min(c['min_margin'] for c in p['independent_recheck'])]
    ax.bar(['Every edge/Young parameter:\nquadratic upper bound','Shared domain certificate:\npositive margin lower bound'],vals,color=['#a85555','#438d78']);ax.axhline(0,color='#555',lw=.8);ax.set_ylim(-.00014,max(vals)*1.22);ax.set_ylabel('Grounded pencil bound');ax.set_title('Constructive separation, case44046; not a timing result')
    for i,v in enumerate(vals):ax.annotate(f'{v:.8g}',(i,v),xytext=(0,8 if v>0 else 12),textcoords='offset points',ha='center')
    fig.savefig(out/'strict_separation.pdf');fig.savefig(out/'strict_separation.png',dpi=210);plt.close(fig)
    (out/'CAPTIONS.md').write_text('budget_curve:48 fresh original-position-disk problems. Same domains, common-root proof cost included.2s fixed search policy; thresholds are complete checked proof delivery times, not new time-limited policies. Shared+cover is a static method, distinct from online9/10-variable governor.\n\nclosed_loop:24 fresh paired worlds,100ms watchdog, all failures retained. The illustrated world is posthoc first edge-success/shared-failure, otherwise first world; exact selection encoded here. Physical success includes actual departure and8s settling after it.\n\nstrict_separation:old constructive example44046. Left:upper bound for one fixed quadratic direction for EVERY admissible independent Young parameter vector. Right:lower sufficient PD margin for entire shared-domain pencil. These are different kinds of bounds, not an effect-size comparison. Complete rational corner proof is separate.\n',encoding='utf8')
    print('3 PDF/PNG figure pairs exported')

if __name__=='__main__':main()
