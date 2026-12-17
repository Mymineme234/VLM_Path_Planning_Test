"""Versioned polyline geometry metrics, independent of planner family.

Coordinates are in MAP UNITS. PathEval legacy smoothness is total absolute
turning in radians here; a degrees alias is included for reporting.
"""
from __future__ import annotations
import math

EPS=1e-9

def _wrap(d):
    return (d+math.pi)%(2*math.pi)-math.pi

def _length(a,b):
    return math.hypot(b[0]-a[0],b[1]-a[1])

def path_metrics(path, world, *, clearance_step=None):
    if len(path)<2:
        raise ValueError('A path must contain at least two points')
    segments=[(a,b,_length(a,b)) for a,b in zip(path,path[1:]) if _length(a,b)>EPS]
    if not segments:
        raise ValueError('A path has no nonzero segments')
    length=sum(d for _,_,d in segments)
    headings=[math.atan2(b[1]-a[1],b[0]-a[0]) for a,b,_ in segments]
    turns=[abs(_wrap(v-u)) for u,v in zip(headings,headings[1:])]
    # Fixed arclength samples. Trapezoid integration avoids waypoint-count bias.
    step=float(clearance_step if clearance_step is not None else min(0.25,world.step))
    if not math.isfinite(step) or step<=0:
        raise ValueError('clearance_step must be > 0')
    weighted=[]; integral=0.; clear_min=math.inf; clear_max=0.
    for a,b,d in segments:
        n=max(1,math.ceil(d/step))
        ds=d/n
        prev=world.clearance(a)
        clear_min=min(clear_min,prev);clear_max=max(clear_max,prev)
        for i in range(1,n+1):
            t=i/n
            cur=world.clearance((a[0]+(b[0]-a[0])*t,a[1]+(b[1]-a[1])*t))
            clear_min=min(clear_min,cur);clear_max=max(clear_max,cur)
            integral+=(prev+cur)*.5*ds
            weighted.append(((prev+cur)*.5,ds))
            prev=cur
    weighted.sort(key=lambda pair:pair[0])
    threshold=.05*length
    cumulative=0.; p05=weighted[-1][0]
    for value,d in weighted:
        cumulative+=d
        if cumulative>=threshold:
            p05=value;break
    chord=_length(path[0],path[-1])
    total_turn=sum(turns)
    return {
        'length':length,
        'length_ratio_euclidean':length/chord if chord>EPS else None,
        'path_waypoint_count':len(path),
        'path_segment_count':len(segments),
        'clearance':{'minimum':clear_min,'average':integral/length,'maximum':clear_max,
                     'p05':p05,'sampling_step':step},
        'turning':{'maximum_angle':max(turns,default=0.),'total_turn':total_turn,
                   'sharp_turn_count':sum(x>math.pi/2 for x in turns)},
        'smoothness':{'smoothness_cost':total_turn, # legacy compatible alias
                      'patheval_smoothness_deg':math.degrees(total_turn),
                      'turn_squared_cost_rad2':sum(x*x for x in turns)},
        'metrics_version':'2.0',
    }
