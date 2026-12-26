import json
from core import ROOT,save
from task_factory import task,FAMILIES
from experiment import run

def configure(sc,method):
    sc=dict(sc,elevation_information='surveyed_height_field',
        enclosure='assumed_jerk' if method=='assumed_realized' else 'global_model' if method=='global_realized' else 'local_model',
        geometry_reference='planned' if method=='local_planned' else 'realized')
    return sc

def execute(sc,method,folder):
    folder.mkdir(parents=True,exist_ok=True)
    result=run(configure(sc,method),folder,mode='guarded');result['mode']=method
    save(folder/'summary.json',result);return result

if __name__=='__main__':
    rows=[]
    for i in range(6):
        seed=21001+i;sc=task(seed,FAMILIES[i])
        for mode in ['local_realized','local_planned']:
            dest=ROOT/'development'/str(seed)/mode
            if (dest/'summary.json').exists():r=json.loads((dest/'summary.json').read_text(encoding='utf8'))
            else:r=execute(sc,mode,dest)
            rows.append(r);save(ROOT/'development/pilots.json',rows)
            print(json.dumps(dict(seed=seed,mode=mode,success=r['success'],release=r['release_time'],error=r['max_formation_error'],cpu=r['planning_cpu_s'],false_accept=r['false_accept'],wall=r['wall_s']),ensure_ascii=False),flush=True)
