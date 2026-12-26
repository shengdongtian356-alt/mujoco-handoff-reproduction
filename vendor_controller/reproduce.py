"""Reproduce in a new directory without overwriting frozen research records."""
import argparse,shutil,subprocess,sys
from pathlib import Path
from core import ROOT

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);ap.add_argument('--smoke',action='store_true');args=ap.parse_args()
    target=Path(args.output).resolve()
    if target.exists():raise FileExistsError('Choose a new output directory; frozen or previous results are not overwritten')
    target.mkdir(parents=True);project=target/'handoff_paper_study';project.mkdir()
    for pattern in ['*.py','*.md','*TEMPLATE.html']:
        for source in ROOT.glob(pattern):shutil.copy2(source,project/source.name)
    for name in ['plant','references']:shutil.copytree(ROOT/name,project/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    fixture=target/'coupled_geometry_admission';fixture.mkdir()
    for name in ['mechanism.json','report.html']:
        shutil.copy2(ROOT.parent/'coupled_geometry_admission'/name,fixture/name)
    def run(*command):
        print('Reproduction:',*command,flush=True);subprocess.run([sys.executable,*command],cwd=project,check=True)
    run('-m','unittest','test_certificate.py','test_public_api.py','test_integration.py')
    run('exact_cone_gap.py')
    if args.smoke:
        run('closed_loop_study.py','--development','--count','1')
        print('Clean-directory proof tests and one actual paired vehicle execution completed:',project,flush=True)
    else:
        run('geometry_comparison.py');run('closed_loop_study.py','--count','12');run('audit_study.py')
        run('audit_geometry_records.py');run('build_artifacts.py')
        print('Full clean-directory reproduction completed:',project,flush=True)

if __name__=='__main__':main()
