import unittest,json,sys
from pathlib import Path
from unittest.mock import patch
import numpy as np
from core import ROOT,Vehicle,Road,graph,support
from role_portfolio import proof_case
from role_gate import RoleGate
sys.path.insert(0,str(ROOT/'analysis_tools'))
from edge_obstruction import obstruction

class RoleTests(unittest.TestCase):
    def test_subgraph_support_monotonicity(self):
        rng=np.random.default_rng(60642);plan={'candidate':9,'anchors':[0,3,4],'slot':[-16,3]}
        for _ in range(100):
            x=rng.uniform(-20,20,(12,2));a=rng.uniform(.02,.98);w,_=graph(plan,a);full=support(x,w,plan)
            for node in [5,9]:
                cut=w.copy();cut[node,:]=cut[:,node]=0;self.assertLessEqual(support(x,cut,plan),full+1e-8)

    def test_added_edge_not_allowed_in_proof_mask(self):
        c={'plan':{'edge_mask':[[1,0],[0,1]]}}
        with self.assertRaises(ValueError):proof_case(c,[[1,1],[1,1]])

    def test_real_total_watchdog_rejects_late_pass(self):
        q=json.loads((ROOT/'exploration/profile_query.json').read_text('utf8'));sc=json.loads((ROOT/'development_priority/51012/reach_priority/scenario.json').read_text('utf8'));p=Vehicle(**sc['vehicle']);road=Road(sc['terrain']);g=RoleGate(ROOT/'test_tmp','minorant')
        class Fake:
            def verify(self,*args):return dict(certified=True,status='PASS')
        g.engine=Fake();belief={int(j):packet for j,packet in q['packets'].items()}
        for packet in belief.values():
            for key in ['state','ground_velocity','ground_acceleration']:packet[key]=np.asarray(packet[key])
        with patch('role_gate.time.perf_counter',side_effect=[0.,.2]):rate,_=g(sc,q['time'],q['alpha'],q['case']['plan'],belief,np.asarray(q['case']['plan']['edge_mask']),p,road,set())
        self.assertEqual(rate,0.);self.assertFalse(g.logs[-1]['certified']);self.assertTrue(g.logs[-1]['search_certified'])

    def test_strict_actual_geometry_edge_obstruction(self):
        f=ROOT/'development_role/51012/role_minorant';qs=json.loads((f/'gate_queries.json').read_text('utf8'));q=next(z for z in qs if z['certified'] and z['alpha']==0);c=json.loads((f/q['box_proof']).read_text('utf8'))['case']
        result=obstruction(c);self.assertTrue(result['all_eta_impossible'])

if __name__=='__main__':unittest.main()
