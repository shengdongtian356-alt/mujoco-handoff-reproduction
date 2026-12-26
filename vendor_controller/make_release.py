"""Self-contained paired-folder archive, verified byte-for-byte and by ZIP CRC."""
import hashlib,json,time,zipfile
from core import ROOT,save

def main():
    main_files=[p for p in ROOT.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix not in ['.pyc','.zip'] and p.name!='MANIFEST.json']
    save(ROOT/'MANIFEST.json',dict(files={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(main_files)},
        note='All main-project files except this self-referential manifest; includes frozen raw data, proofs, source snapshots and manuscript.'))
    sources=main_files+[ROOT/'MANIFEST.json']
    older=ROOT.parent/'coupled_geometry_admission'
    sources += [p for p in older.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix not in ['.pyc','.zip']]
    archive=ROOT.parent/'handoff_paper_study_release.zip';start=time.perf_counter()
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(sources):z.write(p,p.relative_to(ROOT.parent).as_posix())
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for p in sources:assert hashlib.sha256(z.read(p.relative_to(ROOT.parent).as_posix())).digest()==hashlib.sha256(p.read_bytes()).digest()
    result=dict(archive=archive.name,bytes=archive.stat().st_size,files=len(sources),sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
        crc_and_all_source_hashes_verified=True,wall_s=time.perf_counter()-start)
    save(ROOT.parent/'handoff_paper_study_release.json',result);print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':main()
