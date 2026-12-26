"""Conservative public API: exact-verified PASS, FAIL witness, or UNKNOWN.

The frozen float search inherits tiny-weight truncation from the old lab. Do
not extrapolate its numerical routine to arbitrarily small nonzero endpoints.
This wrapper preserves that freeze and refuses unsupported numerical regimes.
Exact verification time is additional to the search's SOFT time budget.
"""
import time
from coupled_certificate import verify
from exact_audit import check

def admit(case,max_cells=2047,time_budget=2.):
    ends=case['ends']
    if any(a not in [0.,1.] and not 1e-8<=a<=1-1e-8 for a in ends):
        return dict(status='UNKNOWN',reason='endpoint_below_supported_weight_scale',certified=False)
    start=time.perf_counter();q=verify(case['x'],case['radii'],case['plan'],ends,case['floor'],
                                    max_cells=max_cells,time_budget=time_budget,keep_leaves=True)
    if q['status']=='PASS':
        try:q['exact_audit']=check(case,q);q['certified']=True
        except (AssertionError,ValueError,ZeroDivisionError) as e:
            q['search_status']='PASS';q['status']='UNKNOWN';q['reason']='exact_verification_failed';q['audit_error']=str(e);q['certified']=False
    else:q['certified']=False
    q['total_with_exact_check_s']=time.perf_counter()-start
    return q
