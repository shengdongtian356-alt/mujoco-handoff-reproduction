from pathlib import Path
import subprocess,sys,json,hashlib
root=Path(__file__).resolve().parents[1]
def run(name,python=None):subprocess.run([python or sys.executable,str(root/name)],cwd=root,check=True)
def main():
    for phase in ['development_diagnostic','fresh_validation']:
        p=json.loads((root/phase/'protocol.json').read_text('utf8'));a=json.loads((root/phase/'aggregate.json').read_text('utf8'));assert a['complete']
        for name,sha in p['sources'].items():assert hashlib.sha256((root/name).read_bytes()).hexdigest()==sha and hashlib.sha256((root/phase/'source_snapshot'/name).read_bytes()).hexdigest()==sha
        assert {(r['seed'],r['mode']) for r in a['results']}=={(c['seed'],m) for c in p['cases'] for m in p['methods']}
    run('test_scheduler.py');run('analysis_tools/scheduler_windows.py');run('analysis_tools/diagnose_unknown.py');run('analysis_tools/audit_scheduler_phase.py');run('analysis_tools/build_scheduler_report.py')
    system=sys.executable
    run('analysis_tools/scheduler_figures.py',system);run('analysis_tools/qa_scheduler.py',system)
    manifest={p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name!='MANIFEST.json'}
    (root/'MANIFEST.json').write_text(json.dumps(manifest,indent=2),encoding='utf8');print('Frozen source/case coverage, audits, figures and report PASS')
if __name__=='__main__':main()
