import unittest,json,time
from pathlib import Path
from unittest.mock import patch
import numpy as np
from core import ROOT,Vehicle,Road
from role_gate import RoleGate
from role_portfolio import proof_case
from fast_shared_certificate import verify
from test_minorant import MinorantTests
from test_roles import RoleTests

class RevisionTests(unittest.TestCase):
    def fixture(self):
        folder=ROOT.parent/'reachable_handoff_lab/loaded_validation/61001/role_minorant'
        queries=json.loads((folder/'gate_queries.json').read_text('utf8'));q=queries[0]
        sc=json.loads((folder/'scenario.json').read_text('utf8'));b={int(j):packet for j,packet in q['packets'].items()}
        for v in b.values():
            for key in ['state','ground_velocity','ground_acceleration']:v[key]=np.asarray(v[key])
        return q,sc,b
    def test_total_watchdog_rejects_search_pass(self):
        q,sc,b=self.fixture();g=RoleGate(ROOT/'test_tmp','minorant')
        class Fake:
            def verify(self,*args):return dict(certified=True,status='PASS')
        g.engine=Fake()
        with patch('role_gate.time.perf_counter',side_effect=[0.,.2]):
            rate,_=g(sc,q['time'],q['alpha'],q['case']['plan'],b,np.asarray(q['case']['plan']['edge_mask']),Vehicle(**sc['vehicle']),Road(sc['terrain']),set())
        self.assertEqual(rate,0.);self.assertTrue(g.logs[-1]['search_certified']);self.assertFalse(g.logs[-1]['certified'])
    def test_deadline_halts_advancement_without_new_proof(self):
        q,sc,b=self.fixture();g=RoleGate(ROOT/'test_tmp','minorant')
        rate,log=g(sc,sc['release_deadline']+.1,.2,q['case']['plan'],b,np.asarray(q['case']['plan']['edge_mask']),Vehicle(**sc['vehicle']),Road(sc['terrain']),set())
        self.assertEqual(rate,0.);self.assertEqual(log['reason'],'deadline_expired_no_advance');self.assertFalse(g.logs)
    def test_cache_never_reuses_a_certificate_across_new_inputs(self):
        q,sc,b=self.fixture();c=q['case'];cache={}
        a=verify(c,'directional_minorant',6,cache);b=verify(c,'directional_minorant',9,cache)
        import copy
        changed=copy.deepcopy(c);changed['floor']=10.
        self.assertFalse(verify(changed,'directional_minorant',9,cache)['certified'])
    def test_exact_projector_identity(self):MinorantTests('test_exact_projector_identity_extreme_displacements').test_exact_projector_identity_extreme_displacements()
    def test_role_monotonicity(self):RoleTests('test_subgraph_support_monotonicity').test_subgraph_support_monotonicity()
    def test_no_added_edges(self):RoleTests('test_added_edge_not_allowed_in_proof_mask').test_added_edge_not_allowed_in_proof_mask()

if __name__=='__main__':unittest.main()
