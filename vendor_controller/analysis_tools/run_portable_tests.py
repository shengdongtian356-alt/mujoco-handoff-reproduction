"""Run the frozen six checks against bundled development input fixtures.

Only the TEST module's fixture root is redirected. Controller/core ROOT and
every frozen source remain unchanged. No held-out result is a test fixture.
"""
import sys,unittest,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core import ROOT
import test_revision
test_revision.ROOT=ROOT/'portable_tests/runner'
result=unittest.TextTestRunner(verbosity=1).run(unittest.defaultTestLoader.loadTestsFromTestCase(test_revision.RevisionTests))
(ROOT/'portable_tests_result.json').write_text(json.dumps(dict(valid=result.wasSuccessful(),tests=result.testsRun,
    failures=[t.id() for t,_ in result.failures],errors=[t.id() for t,_ in result.errors],
    scope='Six frozen revision checks using bundled development input. Controller/core ROOT and frozen source are unchanged; no held-out task is used as a fixture.'),indent=2),encoding='utf8')
raise SystemExit(not result.wasSuccessful())
