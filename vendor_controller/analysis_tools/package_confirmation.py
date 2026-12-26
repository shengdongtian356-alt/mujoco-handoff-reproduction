"""Inventory immutable raw evidence after all execution/audit/visual QA."""
from pathlib import Path
import hashlib,json,subprocess
ROOT=Path(__file__).resolve().parents[1]
def main():
    s=json.loads((ROOT/'confirmation_summary.json').read_text('utf8'));q=json.loads((ROOT/'visual_qa/summary.json').read_text('utf8'));assert s['complete'] and q['valid']
    numerical=ROOT.parent/'handoff_benefit_lab/.venv/Scripts/python.exe'
    probe="import sys,platform,json,importlib.metadata as m; names=['numpy','scipy','cvxpy','clarabel']; print(json.dumps(dict(python=sys.version,platform=platform.platform(),processor=platform.processor(),packages={n:m.version(n) for n in names})))"
    environment=json.loads(subprocess.check_output([str(numerical),'-c',probe],text=True))
    environment['scope']='Environment captured after the fixed timed runs; same numerical interpreter used throughout. Timing is measured on this host, not a hard real-time guarantee.'
    (ROOT/'ENVIRONMENT.json').write_text(json.dumps(environment,indent=2),encoding='utf8')
    (ROOT/'requirements-numerical.txt').write_text('\n'.join(f'{n}=={v}' for n,v in environment['packages'].items())+'\n',encoding='utf8')
    files=[]
    for p in sorted(ROOT.rglob('*')):
        if not p.is_file() or '__pycache__' in p.parts or p.name in ['MANIFEST_SHA256.json'] or p.suffix in ['.pyc','.log']:continue
        files.append(dict(path=p.relative_to(ROOT).as_posix(),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    (ROOT/'MANIFEST_SHA256.json').write_text(json.dumps(dict(complete=True,files=files,scope='Local research snapshot; raw failures and accepted proofs retained; no signature or external archival claim.'),ensure_ascii=False,indent=2),encoding='utf8')
    print('Evidence inventory',len(files),'files',sum(p['bytes'] for p in files),'bytes',flush=True)
if __name__=='__main__':main()
