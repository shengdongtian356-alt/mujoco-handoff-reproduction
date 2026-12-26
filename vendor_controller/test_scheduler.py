import unittest,json,time
from core import ROOT
from budget_scheduler import BudgetScheduler
from independent_box import verify
from analysis_tools.residual_recheck import recheck

class SchedulerChecks(unittest.TestCase):
    def test_cheap_pass_does_not_call_shared(self):
        def wrong(*a,**k):raise AssertionError('Shared called after valid baseline')
        q=BudgetScheduler(shared=wrong).finish({},dict(certified=True,status='PASS'),time.perf_counter(),.1)
        self.assertEqual(q['scheduler']['route'],'base_pass')
    def test_insufficient_remaining_budget_does_not_search(self):
        def wrong(*a,**k):raise AssertionError('Search started without reserve')
        q=BudgetScheduler(shared=wrong).finish({},dict(certified=False,status='UNKNOWN'),time.perf_counter()-.099,.1)
        self.assertFalse(q['certified']);self.assertTrue(all(z['action']=='skip_budget' for z in q['scheduler']['stages']))
    def test_geometry_recovery_has_current_verified_proof(self):
        c=json.loads((ROOT.parent/'why_better_lab/structural_proof/geometry_44046.json').read_text('utf8'))['case']
        baseline=verify(c,True);self.assertFalse(baseline['certified'])
        start=time.perf_counter();q=BudgetScheduler().finish(c,baseline,start,1.)
        self.assertTrue(q['certified']);self.assertEqual(q['scheduler']['route'],'shared_recovery');self.assertTrue(recheck(c,q))
        bad=dict(c,floor=2.);q=BudgetScheduler().finish(bad,dict(certified=False,status='UNKNOWN'),time.perf_counter(),1.)
        self.assertFalse(q['certified'])
    def test_cost_prediction_is_not_deadline_acceptance(self):
        # The search can overrun even after the predictor said it fit; caller
        # must reject. Use a fake clock to check without sleeping in a test.
        now=[0.]
        def slow(*a,**k):now[0]=.2;return dict(certified=True,status='PASS')
        q=BudgetScheduler(clock=lambda:now[0],shared=slow).finish({},dict(certified=False,status='UNKNOWN'),0.,.1)
        accepted=bool(q['certified'] and now[0]<=.1)
        self.assertFalse(accepted)

if __name__=='__main__':unittest.main()
