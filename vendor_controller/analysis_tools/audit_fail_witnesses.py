"""Check actual negative witnesses; UNKNOWN never counted as infeasible."""
import sys,json
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core import ROOT,save
from exact_audit import ff,matrix

def main():
    rows=[]
    for file in sorted((ROOT/'strong_geometry/proofs').glob('*.json')):
        item=json.loads(file.read_text('utf8'));c,q=item['case'],item['result']
        if q['status']!='FAIL':continue
        w=q['counterexample'];x=np.asarray(w['position'],float).copy();origin=np.asarray(c['x'])
        adjusted=[]
        for i,r in enumerate(c['radii']):
            inside=lambda:sum((ff(x[i,a])-ff(origin[i,a]))**2 for a in range(2))<=ff(r)**2
            if not inside():
                assert r>0
                for it in range(20):
                    x[i]=origin[i]+(x[i]-origin[i])*(1-1e-12)
                    if inside():break
                assert inside();adjusted.append(i)
        a=w['alpha'];M=matrix(c,x,[0.]*len(x),a,.5);e,V=np.linalg.eigh(np.asarray(M,float));v=list(map(ff,V[:,0]));val=sum(v[i]*M[i][j]*v[j] for i in range(len(v)) for j in range(len(v)))
        assert val<0,(file.name,float(val))
        rows.append(dict(file=file.name,position=x.tolist(),alpha=a,exact_quadratic=str(val),float_quadratic=float(val),inward_rounding_adjustments=adjusted))
    save(ROOT/'strong_geometry/fail_witness_audit.json',dict(complete=True,rows=rows,scope='Every returned FAIL has an exactly legal position and a negative rational quadratic of the actual zero-error support pencil. Last-bit exterior search witnesses, if any, moved slightly inward and independently retested. UNKNOWN remains unknown.'))
    print('Validated all',len(rows),'FAIL witnesses',flush=True)

if __name__=='__main__':main()
