from pathlib import Path
import hashlib,json

root=Path(__file__).resolve().parents[1]
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    phases=['warm_diagnostic','fresh_validation'];out=[]
    for phase in phases:
        p=json.loads((root/phase/'protocol.json').read_text('utf8'))
        for name,sha in p['sources'].items():
            assert digest(root/name)==sha and digest(root/phase/'source_snapshot'/name)==sha,(phase,name)
        a=json.loads((root/phase/'aggregate.json').read_text('utf8'));assert a['complete']
        assert {(r['seed'],r['mode']) for r in a['results']}=={(c['seed'],m) for c in p['cases'] for m in p['methods']}
        audit=json.loads((root/phase/'audit.json').read_text('utf8'));assert audit['complete'] and len(audit['rows'])==len(a['results'])
        out.append(dict(phase=phase,source_files=len(p['sources']),executions=len(a['results']),worlds=len(p['cases']),complete=True))
    g=json.loads((root/'fresh_geometry/protocol.json').read_text('utf8'));assert digest(root/'fresh_geometry/cases.json')==g['cases_sha256']
    results=json.loads((root/'fresh_geometry/results.json').read_text('utf8'));assert results['complete'] and len(results['rows'])==48
    assert all(set(r['results'])==set(g['methods']) for r in results['rows'])
    summary=json.loads((root/'summary.json').read_text('utf8'));assert summary['complete']
    manifest={p.relative_to(root).as_posix():digest(p) for p in root.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name not in ['MANIFEST.json','INTEGRITY.json']}
    (root/'MANIFEST.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
    (root/'INTEGRITY.json').write_text(json.dumps(dict(valid=True,phases=out,static_problems=48,static_evaluations=240,files=len(manifest),
        source_history='Vehicle core hashes frozen before run and unchanged. Static input/method/budget protocol before run; final static driver/auditor hashes in release manifest, not claimed to have been recorded before run.'),indent=2),encoding='utf8')
    print('Core freeze, complete case coverage, static inputs and artifact manifest PASS')

if __name__=='__main__':main()
