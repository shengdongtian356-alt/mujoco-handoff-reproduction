"""Recompute the whole task contract from saved states and event records."""
import json
import numpy as np
from core import OFFSETS

def check_task(folder,row,sc,times,states,weights,support,ref,violations):
    events=json.loads((folder/'events.json').read_text(encoding='utf8'))
    releases=[e['time'] for e in events if e.get('type')=='member_released']
    release=releases[0] if releases else None
    release_match=len(releases)<=1 and release==row['release_time']
    candidate=row['candidate'];initial=np.asarray(sc['initial']);final=states[-1]
    service=[j for j in range(6,len(final)) if j!=candidate]
    goal=sc['speed']*sc['settings']['duration']*.6
    progresses={str(j):float(final[j,0]-initial[j,0]) for j in service}
    service_ok=all(v>=goal for v in progresses.values())
    fleet=float(np.mean(final[:5,0]-initial[:5,0]))/(sc['speed']*sc['settings']['duration'])
    departed=release is not None and abs(final[5,1]-ref[-1,1])>14 and weights[-1,5].sum()==0
    post_hold=0.;quorum=True;peak_after=0.
    if release is not None:
        plan=json.loads((folder/'plan.json').read_text(encoding='utf8'))['plan']
        indices=np.flatnonzero(times>=release-1e-9)
        retained_error=np.linalg.norm(states[indices][:,[2,3,4],:2]-ref[indices,None,:]-OFFSETS[[2,3,4]],axis=-1).max(axis=1)
        incoming_error=np.linalg.norm(states[indices,candidate,:2]-ref[indices]-plan['slot'],axis=-1)
        error=np.maximum(retained_error,incoming_error);peak_after=float(error.max())
        good=(error<=sc['position_tolerance'])&(support[indices]>=sc['support_floor'])
        for valid in good:post_hold=post_hold+sc['settings']['dt'] if valid else 0.
        quorum=bool(np.all(np.sum(weights[indices].sum(axis=-1)>1e-9,axis=1)>=sc.get('mission_units',6)))
    complete=bool(release is not None and release<=sc['release_deadline'] and departed and
                  post_hold>=sc['post_hold'] and not any(violations.values()) and quorum and service_ok and fleet>=.85)
    admission=any(e.get('type')=='candidate_selected' for e in events)
    false_accept=bool(admission and (release is None or release>sc['release_deadline']))
    progress_difference=max([abs(progresses[k]-row['service_progress_m'][k]) for k in progresses]+[0.])
    conditions=dict(release=release_match,complete=complete==row['success'],departed=departed==row['departed'],
        settled_duration=abs(post_hold-row['post_good_duration'])<1e-9,quorum=quorum==row['quorum_ok'],
        service=service_ok==row['service_ok'],service_progress=progress_difference<1e-9,
        fleet_progress=abs(fleet-row['fleet_progress_fraction'])<1e-12,
        admission=admission==row['admission_declared'],false_accept=false_accept==row['false_accept'],
        post_peak_error=abs(peak_after-row['max_post_error'])<1e-9)
    return dict(all_match=all(conditions.values()),conditions=conditions,complete=complete,release=release,
                departed=bool(departed),post_good_duration=post_hold,service_ok=service_ok,fleet_progress_fraction=fleet,
                scope='Independent reconstruction of recorded discrete-time contract. Release/announcement timestamps come from event records; physical departure, settling, quorum and progress come from50ms states/weights. No continuous guarantee.')
