import json,unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
from core import ROOT,graph,support
from certified_admission import admit
from exact_audit import check
from generic_interval import verify as generic
from closed_loop_study import Recovery

class Integration(unittest.TestCase):
    def mechanism(self):return json.loads((ROOT.parent/'coupled_geometry_admission/mechanism.json').read_text('utf8'))['case']
    def test_leased_mask_exact_agreement(self):
        c=self.mechanism();mask=np.ones((12,12),int);mask[0,1]=mask[1,0]=0
        c['plan']['edge_mask']=mask.tolist();q=admit(c)
        self.assertTrue(q['certified']);self.assertTrue(check(c,q)['valid'])
    def test_no_edges_never_admitted(self):
        c=self.mechanism();c['plan']['edge_mask']=np.zeros((12,12),int).tolist()
        q=admit(c);self.assertEqual(q['status'],'FAIL');self.assertFalse(q['certified'])
        self.assertEqual(support(np.array(c['x']),graph(c['plan'],1)[0],c['plan']),0)
    def test_generic_certificate_exact_checked(self):
        c=self.mechanism();c['radii']=[0.]*12
        q=generic(c);self.assertTrue(q['certified']);self.assertTrue(q['exact_audit']['valid'])
    def test_100ms_overrun_does_not_advance(self):
        c=self.mechanism();nodes=[0,1,2,3,4,5,6]
        log=dict(readiness=True,certificate_nodes=nodes,centers=np.array(c['x'])[nodes].tolist(),radii=c['radii'],interval={'feasible':False})
        sc=dict(settings={'control_dt':.1},transfer_max_rate=.25,support_floor=c['floor']-.002)
        with TemporaryDirectory() as d,patch('closed_loop_study.ORIGINAL_RATE',return_value=(0.,log)),patch('closed_loop_study.admit',return_value={'certified':True,'status':'PASS','cells':1}),patch('closed_loop_study.time.perf_counter',side_effect=[0.,.01,.11]):
            r=Recovery(Path(d));rate,out=r(sc,0.,.75,c['plan'],{},np.ones((12,12)),None,None,set())
            self.assertEqual(rate,0.);self.assertTrue(r.logs[0]['overrun']);self.assertNotIn('coupled_proof',out)

if __name__=='__main__':unittest.main()
