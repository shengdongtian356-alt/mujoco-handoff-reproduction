from pathlib import Path
import json,sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[1]
plt.rcParams.update({'pdf.fonttype':42,'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
def main():
    s=json.loads((root/'summary.json').read_text('utf8'));out=root/'figures';out.mkdir(exist_ok=True)
    fig,axs=plt.subplots(1,2,figsize=(9,3.8),layout='constrained');ms=['box_warm','portfolio'];labs=['Warm edge baseline','Scheduled shared recovery'];vals=[s['methods'][m]['completed'] for m in ms]
    axs[0].bar(labs,vals,color=['#438d78','#d29335']);axs[0].set_ylim(0,25);axs[0].set_ylabel('Complete physical handoffs /24 fresh worlds')
    for i,v in enumerate(vals):axs[0].text(i,v+.3,f'{v}/24',ha='center')
    phase=root/'development_diagnostic';d=json.loads((phase/'aggregate.json').read_text('utf8'));seed=d['results'][0]['seed']
    for m,label,color in [('box_warm','Warm edge','#438d78'),('portfolio','Scheduled shared','#d29335'),('hybrid','Previous shared','#8954b0')]:
        with np.load(phase/str(seed)/m/'trajectory.npz') as z:axs[1].plot(z['time'],z['alpha'],label=label,color=color)
    axs[1].axvline(28,ls='--',color='#aa5555');axs[1].set_xlabel('Actual simulation time (s)');axs[1].set_ylabel('Topology progress');axs[1].set_title(f'Old{seed}: separate diagnostic');axs[1].legend(fontsize=8)
    fig.savefig(out/'scheduler.pdf');fig.savefig(out/'scheduler.png',dpi=220);plt.close(fig)
    (out/'CAPTIONS.md').write_text('Left:24 fresh paired worlds,all failures retained. Full physical task includes actual departure and8s subsequent settling. Right:OLD47002 diagnostic,not pooled with24 new worlds.100ms total certification watchdog,28s release deadline. Timing depends on machine/load. The plot describes a scheduling repair,not proof of universally better control.\n',encoding='utf8')
    print('Scheduler PDF/PNG exported')
if __name__=='__main__':main()
