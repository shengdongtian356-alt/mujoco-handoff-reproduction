from pathlib import Path

source=Path(__file__).with_name('audit_geometry.py')
code=source.read_text('utf8').replace("ROOT/'strong_geometry'","ROOT/'fresh_geometry'")
exec(compile(code,str(source),'exec'),{'__name__':'__main__','__file__':str(source)})
