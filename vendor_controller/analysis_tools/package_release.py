"""Archive all final evidence, never selectively package only successful worlds."""
import sys,json,hashlib,zipfile,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core import ROOT,save

def main():
    needed=['summary.json','audit.json','all_taylor_recheck.json','strong_geometry/audit.json','partition_closed_loop/audit.json','mechanism_ablation/results.json','visual_qa/summary.json','smoke_run/results/summary.json']
    for name in needed:assert (ROOT/name).exists(),name
    for name in ['validation_v2/aggregate.json','strong_geometry/results.json','partition_closed_loop/aggregate.json']:assert json.loads((ROOT/name).read_text('utf8'))['complete']
    dest=ROOT.parent/'handoff_benefit_lab_release.zip';assert not dest.exists()
    folders=['plant','references','analysis_tools','validation_v2','strong_geometry','partition_closed_loop','mechanism_ablation','data','figures','visual_qa','smoke_run/results','accepted_offline_replay','all_edge_replay']
    selected=set(p for p in ROOT.iterdir() if p.is_file() and p.suffix in ['.py','.md','.json','.csv','.html','.txt'])
    for name in folders:
        selected.update(p for p in (ROOT/name).rglob('*') if p.is_file() and '__pycache__' not in p.parts and '.git' not in p.parts)
    # Preserve the existence and exclusion of development/aborted outcomes,
    # without filling the main evidence archive with all development traces.
    for d in ROOT.iterdir():
        if d.is_dir() and (d.name.startswith('development_') or d.name=='validation'):
            selected.update(p for p in d.iterdir() if p.is_file() and p.name in ['aggregate.json','protocol.json','STATUS.md'])
    files=sorted(selected)
    manifest={str(p.relative_to(ROOT)).replace('\\','/'):dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files}
    save(ROOT/'RELEASE_MANIFEST.json',dict(files=manifest,scope='All final48 original +12 exploratory physical runs, all48 static problems and all proofs, failures included; development metadata only. Venv/caches excluded.'))
    files.append(ROOT/'RELEASE_MANIFEST.json')
    with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in files:z.write(p,'handoff_benefit_lab/'+str(p.relative_to(ROOT)).replace('\\','/'))
    with zipfile.ZipFile(dest) as z:assert z.testzip() is None
    sha=hashlib.sha256(dest.read_bytes()).hexdigest();(dest.with_suffix('.sha256')).write_text(sha+'  '+dest.name+'\n',encoding='utf8')
    save(ROOT/'RELEASE_CHECK.json',dict(valid=True,files=len(files),archive_bytes=dest.stat().st_size,archive_sha256=sha,archive=str(dest)))
    print('Complete evidence archive',dest,'files',len(files),'bytes',dest.stat().st_size,flush=True)

if __name__=='__main__':main()
