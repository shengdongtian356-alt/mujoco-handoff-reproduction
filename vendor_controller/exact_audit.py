"""Exact rational positive-definiteness check of recorded PASS evidence.

All finite binary floats are interpreted as exact input numbers. Normalized
projection matrices and beta^2 need no square roots; their entries are rational.
Reconstruct the cover from EXACT x+-r, and enlarge each stored cell radius as
needed. Thus float-rounded root boxes/radii are not taken on faith.
This checks the geometric certificate, not the upstream physical enclosure.
"""
from fractions import Fraction as F
import json,time,math
from pathlib import Path
from core import ROOT,save

def ff(x):return F(float(x))
def positions(x):return [[ff(a) for a in row] for row in x]
def edges(case,alpha):
    p=case['plan'];a=ff(alpha)
    pairs=[(i,j,F(1)) for i,j in [(0,1),(0,2),(0,3),(1,2),(1,3),(2,3),(2,4)]]
    pairs += [(j,5,1-a) for j in [2,3,4]]
    pairs += [(j,p['candidate'],a) for j in p['anchors']]
    return [(i,j,w) for i,j,w in pairs if w and ('edge_mask' not in p or p['edge_mask'][i][j])]

def matrix(case,center,radius,alpha,eta):
    x=positions(center);r=list(map(ff,radius));ed=edges(case,alpha)
    nodes=[2,3,4]+[j for j in [5,case['plan']['candidate']] if any(j in [a,b] for a,b,w in ed)]
    index={j:k for k,j in enumerate(nodes)};n=2*len(nodes);M=[[F(0) for _ in range(n)] for _ in range(n)]
    if isinstance(eta,list):eta={(i,j):ff(v) for i,j,v in eta}
    else:eta=ff(eta)
    for i,j,w in ed:
        d=[x[j][a]-x[i][a] for a in range(2)];length2=sum(a*a for a in d);assert length2>0
        b2=(r[i]+r[j])**2/length2;k=eta.get((min(i,j),max(i,j)),F(1,2)) if isinstance(eta,dict) else eta
        if b2>=1:D=[[F(0),F(0)],[F(0),F(0)]]
        else:
            D=[]
            for a in range(2):
                row=[]
                for b in range(2):
                    G=d[a]*d[b]/length2;P=F(a==b)-G
                    row.append(P if b2==0 else (1-k)*(1-b2)*P-(1/k-1)*b2*G)
                D.append(row)
        for v,sg in [(i,1),(j,-1)]:
            for z,tg in [(i,1),(j,-1)]:
                if v not in index or z not in index:continue
                for a in range(2):
                    for b in range(2):M[2*index[v]+a][2*index[z]+b]+=w*sg*tg*D[a][b]
    for a in range(6):M[a][a]-=ff(case['floor'])
    return M

def positive_definite(M):
    # Exact symmetric Gaussian elimination = LDL^T; Sylvester inertia test.
    A=[row[:] for row in M];pivots=[]
    for k in range(len(A)):
        d=A[k][k];assert d>0,('Nonpositive exact pivot',k,float(d));pivots.append(float(d))
        for i in range(k+1,len(A)):
            for j in range(i,len(A)):
                v=A[i][j]-A[i][k]*A[j][k]/d;A[i][j]=A[j][i]=v
    return min(pivots)

def check(case,q):
    assert q['status']=='PASS';x=positions(case['x']);r=list(map(ff,case['radii']));checks=0;pivots=[]
    # Original active edge balls exclude coincident endpoints, exactly.
    for a in case['ends']:
        for i,j,w in edges(case,a):assert sum((x[j][b]-x[i][b])**2 for b in range(2))>(r[i]+r[j])**2
    if q['root']['passes']:
        for a in case['ends']:pivots.append(positive_definite(matrix(case,case['x'],case['radii'],a,q['root_eta'])));checks+=1
        return dict(valid=True,exact_endpoint_matrices=checks,min_exact_ldl_pivot=min(pivots),coverage='original exact position disks')
    lo=[[z-r[i] for z in row] for i,row in enumerate(x)];hi=[[z+r[i] for z in row] for i,row in enumerate(x)]
    parts={z['id']:z for z in q['splits']};leaves={z['id']:z for z in q['leaves']};gone={z['id']:z for z in q['discarded']}
    stack=[(0,lo,hi)];visited=set();inflations=0
    while stack:
        key,lo,hi=stack.pop();assert key not in visited;visited.add(key)
        if key in parts:
            z=parts[key];j,a,mid=z['vehicle'],z['axis'],ff(z['mid']);assert lo[j][a]<mid<hi[j][a]
            for side,child in enumerate(z['children']):
                l=[row[:] for row in lo];h=[row[:] for row in hi]
                if side==0:h[j][a]=mid
                else:l[j][a]=mid
                stack.append((child,l,h))
        elif key in gone:
            distances=[sum((min(max(x[i][a],lo[i][a]),hi[i][a])-x[i][a])**2 for a in range(2)) for i in range(len(x))]
            assert any(d>r[i]**2 for i,d in enumerate(distances)),('Invalid exact pruning',key)
        else:
            assert key in leaves;z=leaves[key];center=positions(z['center']);radius=[]
            for i in range(len(x)):
                needed=sum(max(abs(lo[i][a]-center[i][a]),abs(hi[i][a]-center[i][a]))**2 for a in range(2))
                value=float(z['radii'][i])
                while ff(value)**2<needed:value=math.nextafter(value,math.inf);inflations+=1
                radius.append(value)
            for a in case['ends']:pivots.append(positive_definite(matrix(case,z['center'],radius,a,z['eta'])));checks+=1
    assert visited==set(parts)|set(leaves)|set(gone)
    return dict(valid=True,exact_endpoint_matrices=checks,min_exact_ldl_pivot=min(pivots),radius_outward_ulps=inflations,
                coverage='exact x+-r root; exact binary split points; all terminal cells accounted for')

def main(all_cases=False):
    start=time.perf_counter();m=json.loads((ROOT/'mechanism.json').read_text('utf8'));out={'mechanism':check(m['case'],m['coupled_result'])}
    print('Exact mechanism passed',time.perf_counter()-start,flush=True)
    if all_cases:
        cases={c['id']:c for c in json.loads((ROOT/'frozen_cases.json').read_text('utf8'))};rows=json.loads((ROOT/'results.json').read_text('utf8'))['rows']
        for z in rows:
            if z['result']['status']=='PASS':out[z['id']]=check(cases[z['id']],z['result']);print(z['id'],'exact PASS',flush=True)
    save(ROOT/'exact_audit.json',dict(results=out,wall_s=time.perf_counter()-start,arithmetic='Python Fraction exact rational LDL and cover',
        scope='PASS bearing-support certificates only; physical ball generation and FAIL witness checks remain separate'))
    print('Exact certificates',len(out),'seconds',time.perf_counter()-start,flush=True)
if __name__=='__main__':
    import sys
    main('--all' in sys.argv)
