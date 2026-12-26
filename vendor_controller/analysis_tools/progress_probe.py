"""Read-only descriptive progress. Never infer significance before fixed N."""
import json
from pathlib import Path
root=Path(__file__).resolve().parents[1];base=root/'loaded_validation'
data=json.loads((base/'aggregate.json').read_text('utf8'));rows=data['results'];by={(r['seed'],r['mode']):r for r in rows};seeds=sorted({r['seed'] for r in rows});ms=['role_edge','role_taylor','role_minorant']
out=dict(worlds=len(seeds),registered=96,complete=data['complete'],elapsed_min=round(data['elapsed_s']/60,1),completed={m:sum(r['success'] for r in rows if r['mode']==m) for m in ms},
    recorded_violating_executions=sum(any(r['violations'].values()) for r in rows),
    descriptive_only_paired={m:dict(wins=sum(by[s,ms[2]]['success'] and not by[s,m]['success'] for s in seeds),losses=sum(by[s,m]['success'] and not by[s,ms[2]]['success'] for s in seeds)) for m in ms[:2]})
print(json.dumps(out,ensure_ascii=False),flush=True)
