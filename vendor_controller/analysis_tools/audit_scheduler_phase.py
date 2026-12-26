from audit_fair_study import audit_phase
from pathlib import Path
import json

root=Path(__file__).resolve().parents[1]
def main():
    for phase in ['development_diagnostic','fresh_validation']:
        audit_phase(phase)
        a=json.loads((root/phase/'aggregate.json').read_text('utf8'))
        for row in a['results']:
            f=root/phase/str(row['seed'])/row['mode']
            for query in json.loads((f/'gate_queries.json').read_text('utf8')):
                if row['mode']!='portfolio':continue
                s=query['scheduler'];assert s is not None
                if s['route']=='base_pass':assert not s['stages']
                if s['route']=='shared_recovery':
                    assert s['base_status']=='UNKNOWN'
                    assert any(z['action']=='attempt' and z['certified'] for z in s['stages'])
                if query['certified']:assert query['wall_s']<=query['budget_s']
        print('Scheduler routing/watchdog',phase,'PASS',flush=True)

if __name__=='__main__':main()
