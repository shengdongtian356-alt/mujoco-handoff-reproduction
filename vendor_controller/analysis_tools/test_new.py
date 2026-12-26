import sys,json,unittest,itertools
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core import ROOT,graph
from taylor_certificate import atoms,verify,verified_pd
from independent_box import geometry,matrix
from exact_audit import ff,positive_definite
from matrix_cube import verify as sdp,warmup

class NewChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.case=json.loads((ROOT/'causal_box_development.json').read_text('utf8'))[1]['case'];cls.case['floor']=.032

    def test_taylor_nonlinear_enclosure_actual_position_box(self):
        c=self.case;A,D,dims=atoms(c,.025);A=np.asarray(A);D=np.asarray(D);rng=np.random.default_rng(1951);x=np.asarray(c['x']);h=np.asarray(c['halfwidths'])
        from core import bearing_matrix
        nodes=[2,3,4,5,c['plan']['candidate']];ix=np.array([2*j+k for j in nodes for k in [0,1]])
        w=graph(c['plan'],.025)[0]
        samples=list(itertools.product([-1,1],repeat=3))+[tuple(rng.uniform(-1,1,len(dims))) for _ in range(150)]
        for z in samples:
            z=np.resize(z,len(dims));xx=x.copy()
            for coordinate,(j,k) in enumerate(dims):xx[j,k]+=h[j,k]*z[coordinate]
            exact=bearing_matrix(xx,w)[np.ix_(ix,ix)];exact[:6,:6]-=c['floor']*np.eye(6)
            affine=A+np.einsum('i,ijk->jk',z,D)
            self.assertGreaterEqual(np.linalg.eigvalsh(exact-affine)[0],-1e-10)

    def test_shared_variable_changes_all_incident_edges(self):
        c=self.case;_,D,dims=atoms(c,.025);l=dims.index((2,0));M=np.asarray(D[l]);self.assertGreater(np.linalg.norm(M[:2,2:4]),0);self.assertGreater(np.linalg.norm(M[:2,4:6]),0)

    def test_residual_rejects_indefinite_and_handles_well_conditioned(self):
        self.assertFalse(verified_pd(np.diag([1.,-1e-12]))[0]);self.assertTrue(verified_pd(np.array([[3.,.4],[.4,2.]]))[0])
        self.assertFalse(verified_pd(np.eye(2),np.eye(2)*1.1)[0])

    def test_vertex_certificate_and_active_zero_endpoint(self):
        q=verify(self.case,max_dims=10);self.assertTrue(q['certified']);self.assertEqual(q['endpoints'][0]['checks'][-1]['matrices'],1024)
        A,D,_=atoms(self.case,0.);self.assertEqual(len(A),8)

    def test_independent_angle_envelope_covers_actual_boxes(self):
        c=self.case;data=geometry(c);rng=np.random.default_rng(771);x=np.asarray(c['x']);h=np.asarray(c['halfwidths'])
        for _ in range(100):
            xx=x+rng.uniform(-1,1,x.shape)*h
            for (i,j),(d,s,beta) in data.items():
                z=xx[j]-xx[i];d=np.asarray(d,float)
                b=(d[0]*z[1]-d[1]*z[0])**2/(float(s)*(z@z));self.assertLessEqual(b,float(beta)+1e-12)

    def test_sdp_result_requires_independently_verified_witness(self):
        warmup();q=sdp(self.case,time_limit=2.);self.assertTrue(q['certified'])
        self.assertTrue(all(min(ch['positive_margin_bound'] for ch in z['checks'])>0 for z in q['endpoints']))
        bad=dict(self.case,floor=2.);self.assertFalse(sdp(bad,2.)['certified'])

    def test_exact_matrix_positive_and_negative(self):
        self.assertGreater(positive_definite([[ff(2),ff(.1)],[ff(.1),ff(1)]]),0)
        with self.assertRaises(AssertionError):positive_definite([[ff(1),ff(2)],[ff(2),ff(1)]])

    def test_strong_partition_cover_uses_anisotropic_input_box(self):
        from online_mc_hierarchy import verify as cover,audit_cover
        warmup();q=cover(self.case,2.);self.assertTrue(q['certified']);self.assertTrue(audit_cover(self.case,q)['valid'])

    def test_dependency_ablation_preserves_affine_map_when_copies_agree(self):
        from dependency_ablation import independent_atoms
        c=self.case;A,D,dims=atoms(c,.025);AA,DD,copies=independent_atoms(c,.025);values={key:.37 if i%2 else -.61 for i,key in enumerate(dims)}
        a=np.asarray(A)+sum((values[key]*np.asarray(m) for m,key in zip(D,dims)),np.zeros_like(np.asarray(A)))
        b=np.asarray(AA)+sum((values[key[2:]]*np.asarray(m) for m,key in zip(DD,copies)),np.zeros_like(np.asarray(AA)))
        self.assertLess(np.max(abs(a-b)),1e-12);self.assertGreater(len(copies),len(dims))

if __name__=='__main__':unittest.main()
