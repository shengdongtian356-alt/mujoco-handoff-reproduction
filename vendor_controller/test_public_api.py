import unittest
from develop import case
from certified_admission import admit

class API(unittest.TestCase):
    def test_recovery_is_exact_verified(self):
        q=admit(case(33003));self.assertEqual(q['status'],'PASS');self.assertTrue(q['exact_audit']['valid'])
    def test_tiny_endpoint_cannot_be_silently_accepted(self):
        c=case(33003);c['ends']=[1e-14,1.];q=admit(c);self.assertEqual(q['status'],'UNKNOWN')
    def test_unknown_is_not_certified(self):
        q=admit(case(33003),max_cells=1);self.assertEqual(q['status'],'UNKNOWN');self.assertFalse(q['certified'])
if __name__=='__main__':unittest.main()
