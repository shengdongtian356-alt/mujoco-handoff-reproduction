"""Call verified shared geometry only AFTER the full strong cheap pathway.

Predicted stage cost is advisory. Only the actual total-time watchdog can
accept a proof. Timing models never certify geometry or physical feasibility.
"""
import time
from taylor_certificate import verify

class BudgetScheduler:
    def __init__(self,clock=time.perf_counter,shared=verify):
        self.clock=clock;self.shared=shared
        self.estimates={6:.015,9:.040,10:.060}

    def finish(self,case,base,start,budget):
        trace=[];result=base
        if base['certified']:
            result['scheduler']=dict(route='base_pass',stages=trace)
            return result
        for dims in [6,9,10]:
            remaining=budget-(self.clock()-start)
            reserve=1.25*self.estimates[dims]+.003
            if remaining<reserve:
                trace.append(dict(dims=dims,action='skip_budget',remaining_s=remaining,required_estimate_s=reserve));continue
            before=self.clock();q=self.shared(case,max_dims=dims);wall=self.clock()-before
            self.estimates[dims]=.8*self.estimates[dims]+.2*wall
            trace.append(dict(dims=dims,action='attempt',wall_s=wall,certified=q['certified']))
            if q['certified']:
                result=q;result['recovered_root']=True
                result['scheduler']=dict(route='shared_recovery',stages=trace,base_status=base['status'])
                return result
        result['scheduler']=dict(route='base_unknown',stages=trace)
        return result
