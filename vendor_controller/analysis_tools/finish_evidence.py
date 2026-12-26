"""Run after timed closed-loop batch; never time competing CPU jobs."""
from pathlib import Path
import subprocess,sys,json,hashlib

root=Path(__file__).resolve().parents[1]
def run(script,python=None):
    subprocess.run([python or sys.executable,str(root/script)],cwd=root,check=True)

def main():
    assert json.loads((root/'fresh_validation/aggregate.json').read_text('utf8'))['complete']
    run('analysis_tools/fresh_geometry.py')
    run('analysis_tools/audit_fresh_geometry.py')
    run('analysis_tools/audit_fair_study.py')
    run('analysis_tools/audit_obstructions.py')
    run('test_fairness.py')
    run('analysis_tools/build_evidence.py')
    run('analysis_tools/evidence_figures.py',python=sys.executable)
    # Preserve the artifact hashes after every audit/report has finished.
    manifest={p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name!='MANIFEST.json'}
    (root/'MANIFEST.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')

if __name__=='__main__':main()
