import unittest,json,sys
from pathlib import Path
from fractions import Fraction as F
import numpy as np
from minorant_certificate import verify
from exact_audit import ff
sys.path.insert(0,str(Path(__file__).resolve().parent/'analysis_tools'))
from residual_recheck import recheck

class MinorantTests(unittest.TestCase):
    def test_exact_projector_identity_extreme_displacements(self):
        rng=np.random.default_rng(60041)
        for k in range(600):
            d=[F(int(x),7) for x in rng.integers(-40,40,2)];e=[F(int(x),13) for x in rng.integers(-60,60,2)]
            n=[d[a]+e[a] for a in range(2)];s=sum(x*x for x in d);q=sum(x*x for x in n)
            if not s or not q:continue
            P=lambda v,l:[[F(a==b)-v[a]*v[b]/l for b in range(2)] for a in range(2)]
            P0=P(d,s);Pn=P(n,q);ee=sum(x*x for x in e)/s;dot=sum(d[a]*e[a] for a in range(2))
            J=[[-(e[a]*d[b]+d[a]*e[b])/s+2*dot*d[a]*d[b]/s**2 for b in range(2)] for a in range(2)]
            R=[[Pn[a][b]-P0[a][b]-J[a][b]+ee*P0[a][b] for b in range(2)] for a in range(2)]
            self.assertGreaterEqual(R[0][0],0);self.assertGreaterEqual(R[1][1],0);self.assertEqual(R[0][0]*R[1][1]-R[0][1]**2,0)

    def test_current_proof_and_changed_floor(self):
        c=json.loads((Path(__file__).resolve().parent/'exploration/51012_280.json').read_text('utf8'))['case'];q=verify(c,6)
        self.assertTrue(q['certified']);self.assertTrue(all(z['min_margin']>0 for z in recheck(c,q)))
        c['floor']=1.;self.assertFalse(verify(c,6)['certified'])

if __name__=='__main__':unittest.main()
