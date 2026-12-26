"""Rebuild matrices and partition covers without the verifier's matrix code."""
import numpy as np

def weights(case,alpha):
    n=len(case['x']);w=np.zeros((n,n));p=case['plan']
    for i,j in [(0,1),(0,2),(0,3),(1,2),(1,3),(2,3),(2,4)]:w[i,j]=w[j,i]=1.
    for j in [2,3,4]:w[5,j]=w[j,5]=1-alpha
    for j in p['anchors']:w[p['candidate'],j]=w[j,p['candidate']]=alpha
    return w

def rebuilt(case,center,radii,alpha,eta=None):
    n=len(center);B=np.zeros((2*n,2*n));w=weights(case,alpha)
    if isinstance(eta,list):eta={(i,j):v for i,j,v in eta}
    for i in range(n):
        for j in range(i+1,n):
            if w[i,j]==0:continue
            d=center[j]-center[i];length=np.linalg.norm(d)
            if length<1e-12:raise ValueError('Undefined bearing')
            g=d/length;P=np.eye(2)-np.outer(g,g)
            if eta is None or radii[i]+radii[j]==0:D=P
            else:
                beta=min(1.,(radii[i]+radii[j])/length);k=eta[i,j] if isinstance(eta,dict) else eta
                D=np.zeros((2,2)) if beta>=1 else (1-k)*(1-beta**2)*P-(1/k-1)*beta**2*np.outer(g,g)
            S=np.zeros((2,2*n));S[:,2*i:2*i+2]=np.eye(2);S[:,2*j:2*j+2]=-np.eye(2)
            B+=w[i,j]*S.T@D@S
    return (B+B.T)/2

def exact_support(case,x,alpha):
    B=rebuilt(case,np.asarray(x),np.zeros(len(x)),alpha);w=weights(case,alpha);r=np.arange(4,10)
    z=np.array([2*j+axis for j in [5,case['plan']['candidate']] if w[j].sum()>1e-12 for axis in range(2)])
    S=B[np.ix_(r,r)]
    if len(z):
        C=B[np.ix_(r,z)];A=B[np.ix_(z,z)];S-=C@np.linalg.pinv(A,rcond=1e-12)@C.T
    return float(np.linalg.eigvalsh((S+S.T)/2)[0])

def check_bound(case,center,radii,eta):
    margins=[]
    for a in case['ends']:
        B=rebuilt(case,center,radii,a,eta);w=weights(case,a)
        nodes=[2,3,4]+[j for j in [5,case['plan']['candidate']] if w[j].sum()>1e-12]
        ids=np.array([2*j+axis for j in nodes for axis in range(2)]);M=B[np.ix_(ids,ids)]
        M[:6,:6]-=case['floor']*np.eye(6);value=float(np.linalg.eigvalsh((M+M.T)/2)[0])
        if value<0:raise AssertionError(('Uncertified leaf',value))
        margins.append(value)
    return min(margins)

def audit(case,result):
    x=np.array(case['x']);r=np.array(case['radii']);status=result['status'];margins=[]
    if status=='FAIL':
        q=result['counterexample'];xx=np.array(q['position'])
        assert np.all(np.linalg.norm(xx-x,axis=1)<=r+1e-8)
        if q.get('support') is None:
            i,j=q['edge'];assert np.linalg.norm(xx[i]-xx[j])<1e-8
        else:
            value=exact_support(case,xx,q['alpha']);assert value<case['floor']-1e-8;assert abs(value-q['support'])<1e-8
        return dict(status=status,valid=True,realizable_counterexample=True)
    if status=='UNKNOWN':return dict(status=status,valid=True,certified=False)
    if result['root']['passes']:
        value=check_bound(case,x,r,result['root_eta'])
        return dict(status=status,valid=True,leaves=1,min_rebuilt_margin=value,coverage='original full position disks')
    table={0:(x-r[:,None],x+r[:,None])};splits={q['id']:q for q in result['splits']};leaves={q['id']:q for q in result['leaves']};removed={q['id']:q for q in result['discarded']}
    assert not(set(splits)&set(leaves) or set(splits)&set(removed) or set(leaves)&set(removed))
    visit=[0];seen=set()
    while visit:
        index=visit.pop();assert index not in seen;seen.add(index);lo,hi=table[index]
        if index in splits:
            q=splits[index];j,axis,mid=q['vehicle'],q['axis'],q['mid'];assert lo[j,axis]<mid<hi[j,axis]
            for side,child in enumerate(q['children']):
                a=lo.copy();b=hi.copy()
                if side==0:b[j,axis]=mid
                else:a[j,axis]=mid
                assert child not in table;table[child]=(a,b);visit.append(child)
        else:
            assert index in leaves or index in removed
            q=(leaves if index in leaves else removed)[index]
            assert np.allclose(lo,q['lo'],rtol=0,atol=1e-12) and np.allclose(hi,q['hi'],rtol=0,atol=1e-12)
            if index in removed:
                closest=np.clip(x,lo,hi);assert np.any(np.linalg.norm(closest-x,axis=1)>r)
            else:
                center=np.array(q['center']);radius=np.array(q['radii'])
                needed=np.linalg.norm(np.maximum(abs(lo-center),abs(hi-center)),axis=1)
                assert np.all(radius>=needed-1e-12)
                margins.append(check_bound(case,center,radius,q['eta']))
    assert seen==set(splits)|set(leaves)|set(removed)
    return dict(status=status,valid=True,leaves=len(leaves),pruned=len(removed),min_rebuilt_margin=min(margins),coverage='all children accounted for; only disjoint cells pruned')
