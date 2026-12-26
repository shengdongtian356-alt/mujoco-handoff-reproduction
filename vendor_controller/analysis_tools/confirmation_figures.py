from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
METHODS=['role_edge','role_taylor','role_minorant'];LABELS=['Optimized edge','Shared Taylor','Complementary shared'];COLORS=['#468976','#8a68a8','#d59332']
plt.rcParams.update({'pdf.fonttype':42,'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
def main():
    s=json.loads((ROOT/'confirmation_summary.json').read_text('utf8'));out=ROOT/'figures';out.mkdir(exist_ok=True)
    fig,axs=plt.subplots(1,3,figsize=(12,3.8),layout='constrained')
    for ax,key,title in [(axs[0],'loaded','96 fresh loaded worlds (primary)'),(axs[1],'mixed','12 separate mixed worlds (regression)')]:
        d=s[key];v=[d['methods'][m]['completed'] for m in METHODS];ax.bar(LABELS,v,color=COLORS);ax.set_ylim(0,d['worlds']+3);ax.set_ylabel('Complete physical handoffs');ax.set_title(title);ax.tick_params(axis='x',labelrotation=18)
        for i,z in enumerate(v):ax.text(i,z+.4,f'{z}/{d["worlds"]}',ha='center')
    p=s['loaded']['paired'];x=np.arange(2);axs[2].bar(x-.17,[r['wins'] for r in p],.34,label='New wins',color=COLORS[2]);axs[2].bar(x+.17,[r['losses'] for r in p],.34,label='New losses',color='#9a5970');axs[2].set_xticks(x,['vs edge','vs Taylor']);axs[2].set_ylabel('Discordant paired worlds');axs[2].set_title('Fixed-N96; two Holm-corrected tests');axs[2].legend()
    axs[2].set_ylim(0,max([1]+[r['wins'] for r in p]+[r['losses'] for r in p])+5)
    axs[2].legend(loc='upper left',ncol=2,frameon=False)
    for i,r in enumerate(p):axs[2].text(i,max(r['wins'],r['losses'])+.3,f'Holm p={r["holm_adjusted_p"]:.3g}',ha='center',fontsize=8)
    fig.savefig(out/'confirmation.pdf');fig.savefig(out/'confirmation.png',dpi=220);plt.close(fig)
    seed=s['representative_seed'];base=ROOT/'loaded_validation'/str(seed)
    fig,axs=plt.subplots(3,1,figsize=(8,8),sharex=True,layout='constrained')
    for mode,label,color in zip(METHODS,LABELS,COLORS):
        with np.load(base/mode/'trajectory.npz') as z:
            axs[0].plot(z['time'],z['alpha'],label=label,color=color);axs[1].plot(z['time'],z['support'],color=color);axs[2].plot(z['time'],abs(z['state'][:,5,1]),color=color)
        summary=json.loads((base/mode/'summary.json').read_text('utf8'))
        if summary['release_time'] is not None:axs[0].plot(summary['release_time'],1,'o',color=color)
    sc=json.loads((base/METHODS[0]/'scenario.json').read_text('utf8'));axs[1].axhline(sc['support_floor'],color='#b45555',ls=':',label='Required support');axs[2].axhline(14,color='#b45555',ls=':',label='Physical departure threshold')
    for ax in axs:ax.axvline(28,ls='--',color='#ad5454');ax.grid(alpha=.18);ax.set_xlim(0,65)
    axs[0].set_title(f'Fresh world{seed}: actual execution, not requested weights');axs[0].set_ylabel('Actual topology progress');axs[0].legend();axs[1].set_ylabel('Retained-role support');axs[1].legend();axs[2].set_ylabel('Old member lateral distance (m)');axs[2].set_xlabel('Physical simulation time (s)');axs[2].legend()
    fig.savefig(out/'paired_closed_loop.pdf');fig.savefig(out/'paired_closed_loop.png',dpi=220);plt.close(fig)
    (out/'CAPTIONS.md').write_text('confirmation: Fixed96 fresh loaded world pairs,3 arms. All failures retained. Two primary paired exact two-sided tests with Holm correction. Separate12 mixed regression worlds are not pooled. Full success requires28s release deadline,physical departure,8s subsequent settling,service and monitored constraints. paired_closed_loop: Representative selected from first strict same-subgraph edge obstruction among first actual shared advancements in winning primary worlds,else first win. This posthoc explanatory selection does not affect counts or inference. Curves are saved actual vehicle trajectories and executed weights. Not hardware or continuous-time safety evidence.\n',encoding='utf8')
    print('Confirmation figures exported',flush=True)
if __name__=='__main__':main()
