"""Wait without loading the timed study CPU, then run the registered regression.

This helper does not alter any frozen experimental source or case.
"""
import hashlib,json,subprocess,sys,time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
def read(path):return json.loads(path.read_text(encoding='utf8'))
def frozen(protocol):
    for name,digest in protocol['sources'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
        assert hashlib.sha256((ROOT/'loaded_validation/source_snapshot'/name).read_bytes()).hexdigest()==digest,name
def main():
    protocol=read(ROOT/'loaded_validation/protocol.json');previous=-1
    while True:
        frozen(protocol);path=ROOT/'loaded_validation/aggregate.json'
        try:data=read(path)
        except (FileNotFoundError,json.JSONDecodeError):time.sleep(5);continue
        n=len(data['results'])
        if n!=previous:print('PRIMARY_COMPLETE_WORLDS',n//3,'/96',flush=True);previous=n
        if data['complete']:break
        time.sleep(5)
    assert len(data['results'])==288
    registration=read(ROOT/'mixed_registration.json')
    mixed=ROOT/'mixed_validation/protocol.json'
    if not mixed.exists():
        subprocess.run([sys.executable,'run_confirmation.py','--phase','mixed_validation'],cwd=ROOT,check=True)
    else:assert read(ROOT/'mixed_validation/aggregate.json')['complete'],'An existing regression is still running'
    actual=read(mixed)
    for key in ['cases','methods','sources']:assert actual[key]==registration[key],key
    subprocess.run([sys.executable,'-m','unittest','test_revision.RevisionTests'],cwd=ROOT,check=True)
    subprocess.run([sys.executable,'analysis_tools/finish_confirmation.py'],cwd=ROOT,check=True)

if __name__=='__main__':main()
