"""Same role-aware subgraphs for every comparator, stronger than full-only.

Adding nonnegative edges cannot reduce the retained-role minimized energy.
The proof may discard a weak optional branch; the EXECUTED graph is unchanged.
"""
import copy,time
import numpy as np
from core import graph,support
from exact_audit import edges,check
from coupled_certificate import bound_check
from coupled_certificate import active_indices
from support_certificate import pencil
from fast_edge import verify as edge
from independent_box import geometry
from fast_shared_certificate import verify as shared
from minorant_certificate import verify as minorant
from taylor_certificate import verify as taylor
from quadratic_certificate import verify as quadratic

def proof_case(case,mask):
    c=copy.deepcopy(case);actual=np.asarray(case['plan']['edge_mask'],int);m=np.asarray(mask,int)
    if m.shape!=actual.shape or np.any(m<0) or np.any(m>actual) or not np.array_equal(m,m.T):raise ValueError('Not a guaranteed symmetric subgraph')
    c['plan']['edge_mask']=m.tolist();return c

class RolePortfolio:
    def __init__(self,kind):self.kind=kind;self.etas={}
    def verify(self,case,start,budget):
        mask=np.asarray(case['plan']['edge_mask'],int);old=mask.copy();old[case['plan']['candidate'],:]=0;old[:,case['plan']['candidate']]=0;new=mask.copy();new[5,:]=0;new[:,5]=0
        order=['old','full','new'] if case['ends'][0]<.5 else ['new','full','old'];variants={'old':old,'new':new,'full':mask};seen=set();stages=[]
        data=geometry(case)
        def finish(q,name):
            q['proof_mask']=variants[name].tolist();q['proof_graph']=name;q['role_trace']=stages;return q
        for name in order:
            if time.perf_counter()-start>=budget:break
            c=proof_case(case,variants[name]);key=tuple((i,j,str(w)) for a in c['ends'] for i,j,w in edges(c,a))
            if key in seen:continue
            seen.add(key)
            if any(support(np.asarray(c['x']),graph(c['plan'],a)[0],c['plan'])<=c['floor']+1e-8 for a in c['ends']):
                stages.append(dict(graph=name,stage='nominal_filter',certified=False));continue
            stamp=time.perf_counter();q=edge(c,False,self.etas.get(name),data=data)
            stages.append(dict(graph=name,stage='cheap_edge',wall_s=time.perf_counter()-stamp,certified=q['certified']))
            if q['certified']:return finish(q,name)
            if self.kind!='edge':
                local_cache={}
                models=['taylor'] if self.kind=='taylor' else ['taylor','directional_minorant']
                for model in models:
                    for dims in [6,9]:
                        if budget-(time.perf_counter()-start)<.012:break
                        stamp=time.perf_counter();q=shared(c,model=model,max_dims=dims,cache=local_cache)
                        stages.append(dict(graph=name,stage='shared',model=model,dims=dims,wall_s=time.perf_counter()-stamp,certified=q['certified']))
                        if q['certified']:return finish(q,name)
                        if q.get('reason')=='affine_center_not_positive':break
            if budget-(time.perf_counter()-start)>=.008:
                stamp=time.perf_counter();q=edge(c,True,self.etas.get(name),data=data);self.etas[name]=q['eta']
                stages.append(dict(graph=name,stage='optimized_edge',wall_s=time.perf_counter()-stamp,certified=q['certified']))
                if q['certified']:return finish(q,name)
        return dict(certified=False,status='UNKNOWN',role_trace=stages,reason='no_current_proof')
