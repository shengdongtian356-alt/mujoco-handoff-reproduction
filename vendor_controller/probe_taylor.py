import json,time
from core import ROOT,save
from taylor_certificate import verify
from matrix_cube import verify as sdp

def main():
    cases=json.loads((ROOT.parent/'handoff_paper_study/geometry_holdout/cases.json').read_text('utf8'));rows=[]
    for c in cases[:12]:
        a=verify(c);b=sdp(c)
        print(c['id'],a['status'],round(a['wall_s'],3),b['status'],round(b['wall_s'],3),flush=True)
        rows.append(dict(id=c['id'],taylor=a,sdp=b))
    save(ROOT/'development_taylor.json',rows)

if __name__=='__main__':main()
