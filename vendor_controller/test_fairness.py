import unittest,json
import numpy as np
from core import ROOT
from independent_box import verify,geometry
from mechanism_proof import components,exact_obstruction

class FairnessChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        donor=ROOT.parent/'handoff_benefit_lab'
        qs=json.loads((donor/'validation_v2/43003/hybrid/gate_queries.json').read_text('utf8'))
        q=next(q for q in qs if q['certified'] and q.get('recovered_root'))
        cls.case=json.loads((donor/'validation_v2/43003/hybrid'/q['box_proof']).read_text('utf8'))['case']
    def test_current_matrix_rechecked_even_with_previous_parameters(self):
        q=verify(self.case,True);self.assertTrue(q['certified'])
        w=verify(self.case,True,q['eta']);self.assertTrue(w['certified']);self.assertTrue(w['warm_passed_current'])
        bad=dict(self.case,floor=2.)
        w=verify(bad,True,q['eta']);self.assertFalse(w['certified']);self.assertFalse(w['warm_passed_current'])
    def test_invalid_parameters_not_used(self):
        q=verify(self.case,True,[[0,1,float('nan')]])
        self.assertFalse(q['warm_available'])
    def test_dual_upper_bounds_every_sampled_parameter_vector(self):
        from independent_box import matrix
        data=geometry(self.case);a=self.case['ends'][0];n=len(matrix(self.case,a,{k:.2 for k in data},data))
        rng=np.random.default_rng(7373);v=rng.normal(size=n)
        z=exact_obstruction(self.case,a,v,data)
        for _ in range(50):
            eta={k:rng.uniform(.001,.999) for k in data}
            self.assertLessEqual(v@matrix(self.case,a,eta,data)@v,z['float_upper']+1e-10)

if __name__=='__main__':unittest.main()
