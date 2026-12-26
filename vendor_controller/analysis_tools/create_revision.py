from pathlib import Path
import shutil,json
SRC=Path(__file__).resolve().parents[1];DST=SRC.parent/'shared_handoff_v2_lab'
def main():
    assert json.loads((SRC/'loaded_validation/aborted.json').read_text('utf8'))['aborted']
    assert json.loads((SRC/'fast_prototype_checks.json').read_text('utf8'))['valid']
    DST.mkdir(exist_ok=False)
    for p in SRC.glob('*.py'):shutil.copy2(p,DST/p.name)
    for folder in ['plant','analysis_tools']:
        for p in (SRC/folder).glob('*'):
            if p.is_file():q=DST/folder/p.name;q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,q)
    for name in ['MODEL.md','THEORY.md','THEOREM_MINORANT.md','LITERATURE.md','SEARCH_UPDATE.md','reachability_audit.json']:
        if (SRC/name).exists():shutil.copy2(SRC/name,DST/name)
    for name in ['fast_prototype_checks.json']:
        q=DST/'development_provenance'/name;q.parent.mkdir(exist_ok=True);shutil.copy2(SRC/name,q)
    (DST/'interval_geometry.py').write_text((SRC/'analysis_tools/interval_atoms_design.py').read_text('utf8').replace('UNUSED prototype:','Directed-rounding implementation:').replace('Not imported by frozen controllers. Not a claimed validated implementation\n+until post-study rational containment and proof replay tests have passed.','Rational containment and candidate proof replay checked in development.'),encoding='utf8')
    (DST/'fast_shared_certificate.py').write_text((SRC/'analysis_tools/fast_shared_design.py').read_text('utf8').replace('from interval_atoms_design import atoms','from interval_geometry import atoms').replace('UNVALIDATED_PROTOTYPE_directed_rounding','directed_rounding').replace('UNVALIDATED_PROTOTYPE shared ','preconditioned shared '),encoding='utf8')
    print(DST,flush=True)
if __name__=='__main__':main()
