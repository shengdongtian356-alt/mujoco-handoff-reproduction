import unittest,numpy as np
from develop import case
from coupled_certificate import verify
from audit_certificate import audit,exact_support

class CertificateTests(unittest.TestCase):
    def test_strict_recovery_and_partition_audit(self):
        c=case(33003);q=verify(c['x'],c['radii'],c['plan'],c['ends'],c['floor'],keep_leaves=True,time_budget=4.)
        self.assertFalse(q['root']['passes']);self.assertEqual(q['status'],'PASS');self.assertTrue(audit(c,q)['valid'])
        # The coverage auditor must notice a removed part of the input domain.
        q['leaves'].pop()
        with self.assertRaises(AssertionError):audit(c,q)
    def test_unknown_does_not_become_rejection(self):
        c=case(33003);q=verify(c['x'],c['radii'],c['plan'],c['ends'],c['floor'],max_cells=1)
        self.assertEqual(q['status'],'UNKNOWN');self.assertNotIn('counterexample',q)
    def test_nonzero_witness_and_singular_endpoints(self):
        c=case(33001);c['floor']=2*exact_support(c,np.array(c['x']),1.)
        q=verify(c['x'],c['radii'],c['plan'],(0.,1.),c['floor']);c['ends']=(0.,1.)
        self.assertEqual(q['status'],'FAIL');self.assertTrue(audit(c,q)['valid'])
        c['floor']=.001;c['radii']=[0.]*12
        q=verify(c['x'],c['radii'],c['plan'],c['ends'],c['floor']);self.assertEqual(q['status'],'PASS');self.assertTrue(audit(c,q)['valid'])
    def test_coincident_edge_has_no_bearing(self):
        c=case(33003);c['radii'][6]=100.
        q=verify(c['x'],c['radii'],c['plan'],c['ends'],c['floor']);self.assertEqual(q['reason'],'undefined_bearing');self.assertTrue(audit(c,q)['valid'])
if __name__=='__main__':unittest.main()
