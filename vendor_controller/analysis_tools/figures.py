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
    out=ROOT/'figures';out.mkdir(exist_ok=True);s=json.loads((ROOT/'summary.json').read_text('utf8'));methods=['root','box','sdp_hybrid','hybrid','sdp_partition'];labels=['Ball/Young','Optimized edge','Matrix cube','Shared geometry','MC + cover*'];colors=['#788b98','#599578','#7a60a0','#d29335','#315d82']
    n=s['methods']['root']['tasks'];fig,ax=plt.subplots(figsize=(6.4,3.4),layout='constrained');values=[s['methods'][m]['complete'] for m in methods];ax.bar(labels,values,color=colors,width=.6);ax.set_ylim(0,n+1);ax.set_ylabel('Complete physical handoffs');ax.set_title(f'{n} paired worlds, all failures retained');ax.set_yticks(np.arange(0,n+1,2));
    for i,v in enumerate(values):ax.text(i,v+.15,f'{v}/{n}',ha='center')
    fig.supxlabel('* Cover baseline: exploratory extension on the same worlds.',fontsize=8)
    fig.savefig(out/'completion.pdf');fig.savefig(out/'completion.png',dpi=240);plt.close(fig)
    a=json.loads((ROOT/'validation_v2/aggregate.json').read_text('utf8'));e=json.loads((ROOT/'partition_closed_loop/aggregate.json').read_text('utf8'));by={(r['seed'],r['mode']):r for r in a['results']+e['results']};seeds=sorted(s['all_worlds']);seed=next((k for k in seeds if by[k,'hybrid']['success'] and not by[k,'box']['success'] and not by[k,'root']['success']),next(k for k in seeds if by[k,'hybrid']['success'] and not by[k,'root']['success']))
    fig,axs=plt.subplots(3,1,figsize=(7,6.8),sharex=True,layout='constrained')
    for m,label,color in zip(methods,labels,colors):
        folder=ROOT/('partition_closed_loop' if m=='sdp_partition' else 'validation_v2')/str(seed)/m
        with np.load(folder/'trajectory.npz') as z:
            axs[0].plot(z['time'],z['alpha'],label=label,color=color);axs[1].plot(z['time'],z['support'],color=color)
            axs[2].plot(z['time'],np.abs(z['state'][:,5,1]),color=color)
    for ax in axs:ax.axvline(28,color='#ba4d56',ls='--',lw=1)
    axs[0].set_ylabel('Topology weight');axs[0].legend(ncol=2,fontsize=9);axs[1].set_ylabel('Retained support');sc=json.loads((ROOT/'validation_v2'/str(seed)/'hybrid/scenario.json').read_text('utf8'));axs[1].axhline(sc['support_floor'],ls=':',color='#ba4d56');axs[2].axhline(14,color='#999',ls=':');axs[2].set_ylabel('Outgoing lateral distance (m)');axs[2].set_xlabel('Actual simulated time (s)');fig.suptitle(f'World {seed}: topology release and physical departure differ')
    fig.savefig(out/'paired_closed_loop.pdf');fig.savefig(out/'paired_closed_loop.png',dpi=240);plt.close(fig)
    g=json.loads((ROOT/'strong_geometry/results.json').read_text('utf8'));names=['root','independent','matrix_cube','matrix_cube_partition','shared_full'];labs=['Ball/Young','Optimized edge','Matrix cube','MC + partition','Shared cover'];fig,ax=plt.subplots(figsize=(7,3.8),layout='constrained');x=np.arange(len(names));ax.bar(x-.16,[g['summary'][m]['certified'] for m in names],width=.32,label='Complete certificate',color='#50838e');ax.bar(x+.16,[g['summary'][m]['within_budget'] for m in names],width=.32,label='Including check <=2s',color='#d29335');ax.set_xticks(x,labs,rotation=10);ax.set_ylim(0,50);ax.set_ylabel('Certified geometry problems /48');ax.legend();fig.savefig(out/'strong_validation.pdf');fig.savefig(out/'strong_validation.png',dpi=240);plt.close(fig)
    (out/'CAPTIONS.md').write_text('These are research plots, not a manuscript.\n\ncompletion:12 paired physical worlds, four frozen execution certifiers plus one exploratory cover extension, full task contract; no static geometry cases are added.\n\npaired_closed_loop:posthoc first sorted world with shared success and root+optimized-edge failure (fallback:root failure).28s dashed deadline,14m actual physical departure threshold. All worlds remain in report.\n\nstrong_validation:48 NEW static geometries, original position-disk domains; full completed certificates and total-cost2s acceptance shown separately. Matrix-Cube with exact shared-position partition is our stronger task adapter of the published mathematical core.\n',encoding='utf8')
    print('Exported three PDF/PNG figure pairs')

if __name__=='__main__':main()

