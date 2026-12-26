"""Exact strict separation: feasible marginal bearing rays, infeasible joint rays.

Binary trigonometric outputs are interpreted as rational direction vectors;
their normalized projectors, cone membership, line incompatibility and a
negative support quadratic form are checked with Fraction, not eigen tolerances.
"""
import json,math
from fractions import Fraction as F
import numpy as np
from core import ROOT,save
from exact_audit import check,ff,positions,edges

def main():
    source=ROOT.parent/'coupled_geometry_admission/mechanism.json'
    m=json.loads(source.read_text('utf8'));c=m['case'];x=positions(c['x']);r=list(map(ff,c['radii']))
    k=c['plan']['candidate'];anchors=c['plan']['anchors'];theta=m['independent_edge_cone_witness']['theta']
    directions={};membership=[]
    for j,t in zip(anchors,theta):
        delta=np.array(c['x'][k])-c['x'][j];co,si=math.cos(t),math.sin(t)
        direction=np.array([[co,-si],[si,co]])@delta;g=list(map(ff,direction));d=[x[k][a]-x[j][a] for a in range(2)]
        det=d[0]*g[1]-d[1]*g[0];g2=sum(z*z for z in g);d2=sum(z*z for z in d)
        line_distance2=det*det/g2
        assert line_distance2<r[k]**2 and sum(d[a]*g[a] for a in range(2))>0
        directions[(j,k)]=g
        membership.append(dict(anchor=j,distance_to_line_squared=str(line_distance2),radius_squared=str(r[k]**2),exact_inside=True))
    # Exact intersection of first two bearing lines is not on the third line.
    normals=[[-directions[(j,k)][1],directions[(j,k)][0]] for j in anchors]
    rhs=[sum(n[a]*x[j][a] for a in range(2)) for n,j in zip(normals,anchors)]
    a,b=normals[:2];det=a[0]*b[1]-a[1]*b[0];assert det
    p=[(rhs[0]*b[1]-a[1]*rhs[1])/det,(a[0]*rhs[1]-rhs[0]*b[0])/det]
    residual=sum(normals[2][a]*p[a] for a in range(2))-rhs[2];assert residual!=0
    # Build exact grounded bearing pencil of independently selected rays.
    nodes=[2,3,4,k];index={j:i for i,j in enumerate(nodes)};M=[[F(0) for _ in range(8)] for _ in range(8)]
    for i,j,w in edges(c,1.):
        g=directions.get((i,j),[x[j][a]-x[i][a] for a in range(2)]);g2=sum(z*z for z in g)
        P=[[F(a==b)-g[a]*g[b]/g2 for b in range(2)] for a in range(2)]
        for v,sv in [(i,1),(j,-1)]:
            for z,sz in [(i,1),(j,-1)]:
                if v not in index or z not in index:continue
                for a in range(2):
                    for b in range(2):M[2*index[v]+a][2*index[z]+b]+=w*sv*sz*P[a][b]
    for a in range(6):M[a][a]-=ff(c['floor'])
    values,V=np.linalg.eigh(np.array([[float(z) for z in row] for row in M]));v=list(map(ff,V[:,0]))
    q=sum(v[a]*M[a][b]*v[b] for a in range(8) for b in range(8));assert q<0
    physical=check(c,m['coupled_result']);assert physical['valid']
    out=dict(valid=True,source='prior development geometry33003; excluded from all holdouts',
        physical_domain_exact_PASS=physical,individual_ray_membership=membership,
        exact_third_line_residual=str(residual),exact_negative_quadratic_form=str(q),negative_quadratic_float=float(q),
        rational_virtual_displacement=[str(z) for z in v],directions={f'{i},{j}':[str(z) for z in g] for (i,j),g in directions.items()},
        claim='Original position domain certifies support>=floor for entire alpha interval; independently feasible rays contain a rigorously bad, jointly unrealizable configuration. No control completion theorem.')
    save(ROOT/'exact_cone_gap.json',out);print('Exact geometric separation verified. Negative quadratic:',float(q),flush=True)

if __name__=='__main__':main()
