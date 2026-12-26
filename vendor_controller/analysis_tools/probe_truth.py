import sys,json,time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core import ROOT,save
from exact_audit import edges,matrix,ff
from taylor_certificate import verify

def numeric(c,alpha,u):
    x=np.asarray(c['x'])+np.asarray(c['halfwidths'])*u.reshape(-1,2);ed=edges(c,alpha)
    nodes=[2,3,4]+[j for j in [5,c['plan']['candidate']] if any(j in [a,b] for a,b,w in ed)];n=2*len(nodes);index={j:k for k,j in enumerate(nodes)};M=np.zeros((n,n))
    for i,j,w in ed:
        d=x[j]-x[i];P=np.eye(2)-np.outer(d,d)/np.dot(d,d)
        for a,sa in [(i,1),(j,-1)]:
            for b,sb in [(i,1),(j,-1)]:
                if a in index and b in index:M[2*index[a]:2*index[a]+2,2*index[b]:2*index[b]+2]+=float(w)*sa*sb*P
    M[:6,:6]-=c['floor']*np.eye(6);return M

def main():
    rows=[];rng=np.random.default_rng(302101)
    for filename in ['51004_100','51004_280','51012_280','51020_280']:
        doc=json.loads((ROOT/'exploration'/f'{filename}.json').read_text('utf8'));c=doc['case'];s=verify(c,max_dims=10);res=[]
        for alpha in c['ends']:
            dim=2*len(c['x']);pts=np.r_[np.zeros((1,dim)),rng.uniform(-1,1,(64,dim))];fun=lambda u:float(np.linalg.eigvalsh(numeric(c,alpha,u))[0])
            vals=np.array([fun(u) for u in pts]);best=None
            for k in np.argsort(vals)[:3]:
                q=minimize(fun,pts[k],method='L-BFGS-B',bounds=[(-1,1)]*dim,options={'maxiter':120,'ftol':1e-12})
                if best is None or q.fun<best.fun:best=q
            u=best.x.reshape(-1,2);x=np.asarray(c['x'])+np.asarray(c['halfwidths'])*u;within=bool(np.all(abs(x-np.asarray(c['x']))<=np.asarray(c['halfwidths'])+1e-12));eig,V=np.linalg.eigh(numeric(c,alpha,best.x));M=matrix(c,x.tolist(),[0.]*len(x),alpha,.5);v=list(map(ff,V[:,0]));Q=sum(v[i]*M[i][j]*v[j] for i in range(len(v)) for j in range(len(v)))
            res.append(dict(alpha=alpha,minimum_found=float(best.fun),within_tolerance=within,position=x.tolist(),exact_quadratic=str(Q),negative=Q<0))
        rows.append(dict(case=filename,shared10=s['certified'],endpoints=res));print(filename,'shared10',s['certified'],'minimum',[z['minimum_found'] for z in res],flush=True)
    save(ROOT/'exploration/truth_probe.json',dict(rows=rows,scope='Exploratory nonlinear minimization. Exact negative quadratic at stored geometry, domain membership currently float+tolerance. Positive optimization result is NOT a robustness certificate.'))

if __name__=='__main__':main()
