"""Author controller and FormationManager, adapted to moving Ackermann vehicles.

The BSD-licensed upstream files are imported without editing.  The car
allocation, two prescribed leaders, causal packet mask, and a common approach
pilot are adaptations, and invalidate inheritance of the point-model theorem.
"""
from pathlib import Path
import sys
from dataclasses import replace,asdict
import numpy as np

sys.path.insert(0,str(Path(__file__).parent/'references/omrs_source/src'))
from constrained_omrs.controller import SmoothBacksteppingController,ControllerConfig
from constrained_omrs.reconfiguration import FormationManager
from constrained_omrs.scenario import Scenario,ReconfigurationConfig,JoinRequest,LeaveRequest
from core import OFFSETS,BASE,OLD,reference,trajectory_velocity,commands,quantities


class OMRSAdapter:
    def __init__(self,sc,p):
        self.sc=sc;self.p=p;self.n=len(sc['initial']);self.last=None
        initial=np.asarray(sc['initial'],float);off=np.zeros((self.n,2));off[:6]=OFFSETS
        active=np.zeros(self.n,bool);active[:6]=True
        cfg=sc.get('omrs_config',{})
        self.config=ControllerConfig(k1=cfg.get('k1',.10),k2=cfg.get('k2',.5),k3=cfg.get('k3',1.2),
            max_virtual_speed=cfg.get('max_virtual_speed',1.2))
        rc=ReconfigurationConfig(rho_initial_margin=.5,rho_contraction_rate=.4,lambda_rho=2.,
            edge_activation_margin=.15,min_switch_dwell_time=1.,join_handover_duration=cfg.get('handover',4.),
            join_prospective_min_duration=.5,join_activation_error_tolerance=.65)
        paper_sc=Scenario(desired_positions=off,initial_positions=initial[:,:2],
            initial_velocities=np.zeros((self.n,2)),initial_active=active,
            initial_edges=tuple(BASE+OLD),join_requests=(),leave_requests=(),collision_distance=2.7,
            sensing_distance=sc['settings']['radio_range'],reconfiguration=rc,
            duration=sc['settings']['duration'],dt=sc['settings']['control_dt'])
        self.manager=FormationManager(paper_sc)
        self.controller=SmoothBacksteppingController(self.n,2,2.7,paper_sc.sensing_distance,self.config)
        self.plan=None;self.events=[];self.edge_overrides=False;self.realization=[];self.failures=[]

    def start(self,plan,states,t):
        self.plan=plan;self.manager.current_desired_positions[plan['candidate']]=plan['slot']
        req=JoinRequest(plan['candidate'],t,num_edges=len(plan['anchors']))
        self.manager._start_join(req,states[:,:2],t)
        # The matched-selection baseline uses exactly the candidate and anchor
        # set chosen by the shared finite library. Only this supervisory edge
        # assignment changes; all prospective dynamics/control stay upstream.
        if self.sc['method']=='omrs_matched':
            self.manager.prospective.clear()
            for j in plan['anchors']:
                self.manager._assign_prospective((plan['candidate'],j),self.manager.current_desired_positions,
                    states[:,:2],t,'join')
            self.edge_overrides=True

    def update(self,t,states,available):
        velocity=states[:,3,None]*np.c_[np.cos(states[:,2]),np.sin(states[:,2])]
        _,feed=reference(self.sc,t)
        # A manager cannot use missing states. It pauses, and the local vehicle
        # safety/navigation layers continue using their delivered information.
        needed=np.flatnonzero(self.manager.controlled)
        if all(j in available for j in needed):
            self.manager.process(t,states[:,:2],velocity-feed)
        self.last=states.copy()

    def graph(self,t):
        w=np.zeros((self.n,self.n))
        for i,j in self.manager.established_edges:
            ramp=self.manager.handover_progress((i,j));value=1. if ramp is None else ramp[0]
            w[i,j]=w[j,i]=value
        alpha=0.
        if self.plan and self.manager.active[self.plan['candidate']]:
            ramps=[self.manager.handover_progress(e) for e in self.manager.join_handovers]
            alpha=min((v[0] for v in ramps if v is not None),default=1.)
        return w,self.manager.current_desired_positions.copy(),alpha

    def joined(self):
        return self.plan is not None and bool(self.manager.active[self.plan['candidate']])

    def leave(self,t,states):
        self.manager._start_leave(LeaveRequest(5,t),states[:,:2],t)
        self.manager.process(t,states[:,:2],np.zeros((self.n,2)))
        # Existing retained graph is connected in this task. The full author's
        # bridge planner remains present and will execute if an edge removal
        # disconnects a different task graph.
        self.events.extend(dict(time=e.time,type='omrs_'+e.kind,robot=e.robot,
            added=e.edges_added,removed=e.edges_removed) for e in self.manager.switch_events)

    def allocate(self,states,acceleration,road):
        """Allocate planar acceleration to longitudinal force and front steer.

        The physical actuator lag, power envelope and wheel-rate constraints
        are still enforced by the exact shared plant, not by this algebra.
        """
        p=self.p;h=np.c_[np.cos(states[:,2]),np.sin(states[:,2])];left=np.c_[-h[:,1],h[:,0]]
        _,q=quantities(states,np.zeros((self.n,2)),p,road)
        parallel=np.sum(acceleration*h,axis=1);lateral=np.sum(acceleration*left,axis=1)
        lookahead=self.sc.get('omrs_config',{}).get('lookahead',2.)
        vh=states[:,3]*np.cos(q['grade']);curvature=np.tan(states[:,4])/p.wheelbase
        parallel=parallel+lookahead*vh**2*curvature**2
        force=p.mass*parallel+q['resistance']+q['grade_force']
        envelope=np.minimum(p.force,p.power/np.maximum(states[:,3],1e-6))
        effort=np.where(force>=0,force/envelope,force/p.brake)
        delta_rate=p.wheelbase*np.cos(states[:,4])**2/(lookahead*np.maximum(vh,.3))*(
            lateral-vh**2*curvature-lookahead*parallel*curvature)
        steer=states[:,4]+p.steer_tau*delta_rate
        return np.c_[effort,steer]

    def command(self,t,states,desired,road,fresh,own_states):
        ref,feed=reference(self.sc,t)
        h=np.c_[np.cos(states[:,2]),np.sin(states[:,2])];left=np.c_[-h[:,1],h[:,0]]
        _,physical=quantities(states,np.zeros((self.n,2)),self.p,road)
        vh=states[:,3]*np.cos(physical['grade']);lookahead=self.sc.get('omrs_config',{}).get('lookahead',2.)
        output=states[:,:2]+lookahead*h
        v=vh[:,None]*h+lookahead*(vh*np.tan(states[:,4])/self.p.wheelbase)[:,None]*left
        present=states[:,0]>-9000
        controlled=self.manager.controlled.copy()&present;controlled[:2]=False
        interactions=[e for e in self.manager.controller_interactions() if fresh[e.edge] and all(present[j] for j in e.edge)]
        u=commands(own_states,desired,self.p,road)
        try:
            result=self.controller.control(output-ref,v-feed,interactions,controlled)
        except FloatingPointError as exc:
            self.failures.append(dict(time=t,reason=str(exc)))
            return u,np.zeros((self.n,2))
        paper_u=np.asarray(result['u']).copy()
        # Every actuator has its current local state even when the supervisor's
        # copy is delayed. Reevaluate the exact upstream row with that local
        # measurement; other robots remain timestamped communicated estimates.
        for i in np.flatnonzero(controlled):
            local_output=output.copy();local_velocity=v.copy()
            hh=np.array([np.cos(own_states[i,2]),np.sin(own_states[i,2])]);ll=np.array([-hh[1],hh[0]])
            _,qq=quantities(own_states[i:i+1],np.zeros((1,2)),self.p,road)
            speed=own_states[i,3]*np.cos(qq['grade'][0])
            local_output[i]=own_states[i,:2]+lookahead*hh
            local_velocity[i]=speed*hh+lookahead*speed*np.tan(own_states[i,4])/self.p.wheelbase*ll
            try:
                paper_u[i]=self.controller.control(local_output-ref,local_velocity-feed,interactions,controlled)['u'][i]
            except FloatingPointError as exc:
                self.failures.append(dict(time=t,vehicle=int(i),reason=str(exc)))
        # Dynamic inversion for z=p+lookahead*heading. The full upstream
        # acceleration acts on this virtual output, while the shared physical
        # actuators retain lag and bounds. Exact requests are retained in logs.
        car_u=self.allocate(own_states,paper_u,road)
        mask=controlled.copy()
        if self.plan:
            k=self.plan['candidate'];error=np.linalg.norm(states[k,:2]-(ref+self.plan['slot']))
            # Common path pilot avoids the point controller requesting reverse
            # travel from a car with no reverse gear. A disclosed smooth blend
            # gives full published acceleration control in the final 1 m.
            blend=float(np.clip((3.-error)/2.,0.,1.))
            pilot=commands(own_states[k],trajectory_velocity(own_states[k],self.plan['path'],t,self.p),self.p,road)[0]
            car_u[k]=(1-blend)*pilot+blend*car_u[k]
        u[mask]=car_u[mask]
        # Compare the requested acceleration with the same virtual output z,
        # not with rear-axle acceleration. This is before the downstream safety
        # brake and exogenous disturbance; the independent trace audit includes
        # both. Current own states and the exact height-field derivative are used.
        from plant.kinematics import ground_motion
        achieved=quantities(own_states,u,self.p,road)[0]
        ground_v,ground_a,_,_=ground_motion(own_states,self.p,road)
        hh=np.c_[np.cos(own_states[:,2]),np.sin(own_states[:,2])]
        ll=np.c_[-hh[:,1],hh[:,0]]
        vh=np.sum(ground_v*hh,axis=1);apar=np.sum(ground_a*hh,axis=1)
        curvature=np.tan(own_states[:,4])/self.p.wheelbase
        curvature_rate=achieved[:,4]/(self.p.wheelbase*np.cos(own_states[:,4])**2)
        yaw_rate=achieved[:,2];yaw_acc=apar*curvature+vh*curvature_rate
        actual=ground_a+lookahead*(yaw_acc[:,None]*ll-yaw_rate[:,None]**2*hh)
        self.realization.append(dict(time=t,max_error=float(np.linalg.norm(actual[mask]-paper_u[mask],axis=1).max(initial=0)),
            max_requested_accel=float(np.linalg.norm(paper_u[mask],axis=1).max(initial=0)),
            prospective=len(self.manager.prospective),established=len(self.manager.established_edges)))
        self.manager.integrate_relaxations(self.sc['settings']['control_dt'],states[:,:2])
        return u,paper_u

    def metadata(self):
        return dict(upstream_commit='cb87f91aaaa4e652de043704ce4dfb989e10bcde',config=asdict(self.config),
            realization_error_scope='Current virtual-output acceleration before downstream safety and disturbance; no original point-model guarantee transfers',
            reconfiguration=asdict(self.manager.scenario.reconfiguration),edge_assignment_override=self.edge_overrides,
            barrier_domain_failures=self.failures,
            upstream_switches=[dict(time=e.time,kind=e.kind,robot=e.robot,edges_added=e.edges_added,edges_removed=e.edges_removed)
                for e in self.manager.switch_events],realization=self.realization)
