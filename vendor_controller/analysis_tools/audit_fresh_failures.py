from pathlib import Path

source=Path(__file__).with_name('audit_fail_witnesses.py')
code=source.read_text('utf8').replace("ROOT/'strong_geometry/proofs'","ROOT/'fresh_geometry/proofs'").replace("ROOT/'strong_geometry/fail_witness_audit.json'","ROOT/'fresh_geometry/fail_witness_audit.json'")
exec(compile(code,str(source),'exec'),{'__name__':'__main__','__file__':str(source)})
