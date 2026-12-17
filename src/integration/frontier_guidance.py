"""E6 pilot: VLM selects a reachable frontier from public BeliefSnapshot.

This intentionally does NOT modify any P3 modules or classical planners.
Simulator-only TrueWorldGrid appears ONLY in simulate_guided_navigation;
client/selector receives a detached BeliefSnapshot and public mission goal.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from collections import Counter
import hashlib
import io
import json
import math
import time

from src.environments.observation_raycast import UNKNOWN, FREE, OCCUPIED, TrueWorldGrid, SensorSpec, observe
from src.environments.belief_map import BeliefSnapshot, BeliefMap
from src.environments.frontier import rank_frontiers
from src.environments.online_navigation import (NavigationSpec, NavigationResult, plan_belief_path,
                                                  _cell_from_world, _cell_center,
                                                  _direction_to_unknown, _yaw_to_cell)


from .common import response_accounting, merge_failure, summarize_navigation_calls

SYSTEM_PROMPT = ("You are a high-level frontier selector for 2D robot exploration. "
                 "The gray cells are UNKNOWN, NOT obstacles or free space. "
                 "Choose ONE candidate ID from the supplied reachable candidates. "
                 "Never invent a target or claim unseen obstacle information. "
                 "Return ONLY JSON: {\"candidate_id\": integer}. "
                 "The classical planner, NOT you, will compute and validate paths.")


@dataclass(frozen=True)
class E6Spec:
    model_alias: str = 'scripted_test_only'
    call_policy: str = 'event_driven'
    period: int = 5
    max_vlm_calls: int = 2
    max_candidates: int = 12
    fallback_policy: str = 'nearest'
    max_output_tokens: int = 120

    def __post_init__(self):
        if self.call_policy not in ('one_shot', 'periodic', 'event_driven', 'uncertainty_driven'):
            raise ValueError('Invalid E6 call policy')
        if self.fallback_policy not in ('nearest', 'information_gain'):
            raise ValueError('Invalid E6 fallback policy')
        for key in ('period', 'max_candidates', 'max_output_tokens'):
            if type(getattr(self, key)) is not int or getattr(self, key) <= 0:
                raise ValueError(f'Invalid {key}')
        if type(self.max_vlm_calls) is not int or self.max_vlm_calls < 0:
            raise ValueError('Invalid max_vlm_calls')
        if not isinstance(self.model_alias, str) or not self.model_alias.strip():
            raise ValueError('Invalid model alias')


def make_candidate_context(belief: BeliefSnapshot, position: tuple[float,float],
                           goal: tuple[float,float], gain_radius_cells:float,
                           max_candidates:int=12) -> tuple[dict, tuple]:
    """Only public data; candidate IDs are region_id, not arbitrary coordinates."""
    if not isinstance(belief,BeliefSnapshot):
        raise TypeError('E6 selector accepts BeliefSnapshot only')
    ranking=rank_frontiers(belief,'nearest',pose_xy=position,gain_radius_cells=gain_radius_cells)
    available=tuple(c for c in ranking.candidates if c.reachable)[:max_candidates]
    h,w=belief.shape
    payload={'schema':'e6_frontier_choice_v1','belief_shape_yx':[h,w],
             'pose_world_xy':list(position),'goal_world_xy':list(goal),
             'known_free':belief.counts()['free'],'unknown':belief.counts()['unknown'],
             'candidates':[{'candidate_id':c.region_id,
                            'target_cell_xy':list(c.target_cell_xy),
                            'distance_known_free_steps':c.geodesic_steps,
                            'unknown_gain_proxy':c.unknown_gain_cells} for c in available],
             'instruction':'Choose exactly one candidate_id from candidates. Return JSON only.'}
    return payload,available


def render_public_belief_png(belief:BeliefSnapshot,position:tuple[float,float],
                             goal:tuple[float,float],candidates:tuple) -> bytes:
    """Render only public belief; NEVER inspect simulator truth or private map."""
    from PIL import Image, ImageDraw
    if not isinstance(belief,BeliefSnapshot):
        raise TypeError('No ground truth accepted by renderer')
    import numpy as np
    grid=belief.cells
    h,w=grid.shape
    rgb=np.zeros((h,w,3),dtype=np.uint8)
    rgb[grid==UNKNOWN]=(153,160,169)
    rgb[grid==FREE]=(244,247,242)
    rgb[grid==OCCUPIED]=(44,53,68)
    scale=max(6,min(20,int(680/max(h,w))))
    img=Image.fromarray(rgb,'RGB').resize((w*scale,h*scale),resample=Image.Resampling.NEAREST)
    d=ImageDraw.Draw(img)
    def pix(pos): return ((pos[0]-belief.origin[0])*scale,(pos[1]-belief.origin[1])*scale)
    for c in candidates:
        cx,cy=pix(c.target_world_xy)
        r=max(2,scale//4)
        d.ellipse((cx-r,cy-r,cx+r,cy+r),fill=(46,122,220))
        d.text((cx+r+1,cy-r),str(c.region_id),fill=(18,34,76),stroke_width=1,stroke_fill='white')
    x,y=pix(position);r=max(3,scale//3)
    d.ellipse((x-r,y-r,x+r,y+r),fill=(20,164,91),outline='white')
    x,y=pix(goal)
    d.rectangle((x-r,y-r,x+r,y+r),outline=(220,113,28),width=max(2,scale//6))
    b=io.BytesIO();img.save(b,format='PNG');return b.getvalue()


def parse_choice(text:str, allowed_ids:set[int])->int:
    if not isinstance(text,str) or len(text)>20000:
        raise ValueError('Response text invalid')
    s=text.strip()
    if s.startswith('```'):
        lines=s.splitlines()
        if len(lines)<3 or not lines[-1].strip().startswith('```'):
            raise ValueError('Malformed code fence')
        s='\n'.join(lines[1:-1]).strip()
    try: obj=json.loads(s)
    except (json.JSONDecodeError,TypeError) as exc:
        raise ValueError('invalid_json') from exc
    if not isinstance(obj,dict) or set(obj.keys())!={'candidate_id'}:
        raise ValueError('invalid_schema')
    choice=obj['candidate_id']
    if type(choice) is not int or choice not in allowed_ids:
        raise ValueError('invalid_candidate_id')
    return choice


def _should_call(spec:E6Spec, frontier_index:int, candidates:tuple)->bool:
    if not candidates:return False
    if spec.call_policy=='one_shot':return frontier_index==1
    if spec.call_policy=='periodic':return (frontier_index-1)%spec.period==0
    if spec.call_policy=='event_driven':return True
    if len(candidates)<2:return False
    return abs(candidates[0].geodesic_steps-candidates[1].geodesic_steps)<=2


def choose_frontier(belief:BeliefSnapshot, position:tuple[float,float],goal:tuple[float,float],
                    gain_radius_cells:float, spec:E6Spec, client:Any,
                    frontier_index:int, calls_so_far:int, artifact_sink=None)->tuple[tuple[int,int]|None,dict]:
    """Select a validated FREE/reachable frontier; fail closed to deterministic fallback.

    'client' is an existing VLM .generate(VLMRequest) or an isolated test stub.
    No client is called once the strict call budget is consumed.
    """
    ctx,candidates=make_candidate_context(belief,position,goal,gain_radius_cells,spec.max_candidates)
    info={'kind':'fallback','reason':'no_candidates','requested':False,
          'response_received':False,'parsed':False,'geometry_valid':False,'accepted':False,'latency_s':0.0,
          'candidate_count':len(candidates)}
    if not candidates:return None,info
    fallback=candidates[0]
    if spec.fallback_policy=='information_gain':
        # Match the UNTRUNCATED P3.3 information_gain baseline for fair fallback.
        gain_ranking=rank_frontiers(belief,'information_gain',pose_xy=position,
                                    gain_radius_cells=gain_radius_cells)
        fallback=next(c for c in gain_ranking.candidates if c.reachable)
    if client is None or calls_so_far>=spec.max_vlm_calls or not _should_call(spec,frontier_index,candidates):
        info.update(reason=('budget_or_call_policy' if client is not None else 'no_vlm_client'),
                    candidate_id=fallback.region_id)
        return fallback.target_cell_xy,info
    info.update(requested=True,reason='request_error')
    start=time.perf_counter()
    try:
        from src.vlm.schemas import VLMRequest
        img=render_public_belief_png(belief,position,goal,candidates)
        if artifact_sink is not None:
            artifact_sink('image',frontier_index,img)
            artifact_sink('prompt',frontier_index,{'system':SYSTEM_PROMPT,'user':ctx})
        req=VLMRequest(model_alias=spec.model_alias,system_prompt=SYSTEM_PROMPT,
                       user_prompt=json.dumps(ctx,ensure_ascii=False,sort_keys=True),
                       image_png=img,temperature=0.0,max_output_tokens=spec.max_output_tokens)
        response=client.generate(req)
        info.update(response_received=True, **response_accounting(response))
        if artifact_sink is not None:
            artifact_sink('response',frontier_index,response.text)
        info.update(response_received=True,provider=getattr(response,'provider',None),
                    model_id=getattr(response,'model_id',None),
                    image_sha256=hashlib.sha256(img).hexdigest())
        selected_id=parse_choice(response.text,{c.region_id for c in candidates})
        info['parsed']=True
        target=next(c.target_cell_xy for c in candidates if c.region_id==selected_id)
        if not belief.can_execute_cell(*target):
            raise ValueError('unobserved_target')
        info['geometry_valid']=True
        info.update(kind='vlm_accepted',reason='accepted',accepted=True,candidate_id=selected_id)
        return target,info
    except Exception as exc:
        # Do not write provider response or HTTP exception body into public log.
        merge_failure(info,exc,'proposal' if info['response_received'] else 'request')
        info['error_reason']=getattr(exc,'reason',None) if type(exc).__name__=='VLMAPIError' else None
        reason=getattr(exc,'reason',None)
        info.update(reason=(str(reason)[:60] if reason else type(exc).__name__),
                    kind='fallback',candidate_id=fallback.region_id)
        return fallback.target_cell_xy,info
    finally:
        info['latency_s']=round(time.perf_counter()-start,6)


def simulate_guided_navigation(world:TrueWorldGrid,*,start_xy:tuple[float,float],
                               goal_xy:tuple[float,float],sensor:SensorSpec,
                               nav_spec:NavigationSpec, e6_spec:E6Spec,client:Any=None,
                               artifact_sink=None)->dict:
    """E6 pilot simulator, standalone from immutable P3.4 baseline.

    Shared components: P3.1 observe, P3.2 fuse, P3.3 rank, P3.4 known-FREE BFS and
    exact same cell execution safety checks. World never passed to client/choice.
    """
    if not isinstance(world,TrueWorldGrid):raise TypeError('Expected simulator world')
    if not isinstance(sensor,SensorSpec) or not isinstance(nav_spec,NavigationSpec) or not isinstance(e6_spec,E6Spec):
        raise TypeError('Invalid specifications')
    start=_cell_from_world(world.origin,start_xy)
    goal=_cell_from_world(world.origin,goal_xy)
    if not world.in_bounds(*start) or not world.free_at(*start):raise ValueError('Invalid start')
    if not world.in_bounds(*goal):raise ValueError('Invalid goal bounds')
    pos=_cell_center(world.origin,start);dest=_cell_center(world.origin,goal)
    yaw=math.radians(nav_spec.initial_yaw_deg)
    belief=BeliefMap(world.shape,origin=world.origin,conflict_policy='reject')
    scans=moves=replans=rotations=frontier_selections=provider_calls=accepted=fallbacks=received=0
    events=[];track=[pos];status='scan_budget_exhausted';success=False;stagnant=0
    for _ in range(nav_spec.max_scans):
        frame=observe(world,x=pos[0],y=pos[1],yaw_rad=yaw,sensor=sensor)
        fused=belief.fuse(frame);snap=belief.snapshot();scans+=1
        current=_cell_from_world(snap.origin,pos)
        log={'scan':scans,'pose_xy':list(pos),'yaw_deg':round(math.degrees(yaw)%360,8),
             'newly_known':fused.newly_free+fused.newly_occupied,
             'unknown':fused.unknown,'known_free':fused.known_free,
             'known_occupied':fused.known_occupied}
        if current==goal:
            status='reached_goal';success=True;log['action']='arrived';events.append(log);break
        if replans>=nav_spec.max_replans:
            status='replan_budget_exhausted';log['action']='stop';events.append(log);break
        replans+=1
        route=plan_belief_path(snap,current,goal,'conservative')
        target=goal;decision='goal'
        if route is None and nav_spec.unknown_policy=='exploratory':
            guess=plan_belief_path(snap,current,goal,'exploratory')
            if guess and len(guess)>1:
                route=guess;decision='goal_hypothesis'
        if route is None:
            frontier_selections+=1
            target,choice=choose_frontier(snap,pos,dest,nav_spec.gain_radius_cells,
                                          e6_spec,client,frontier_selections,provider_calls,artifact_sink)
            if choice['requested']:provider_calls+=1
            if choice['response_received']:received+=1
            choice['proposal_accepted']=bool(choice['accepted'])
            if choice['accepted']:accepted+=1
            else:fallbacks+=1
            # Do not get stuck choosing current cell with zero information gain.
            if target==current and not log['newly_known']:
                _,all_cands=make_candidate_context(snap,pos,dest,nav_spec.gain_radius_cells,
                                                   e6_spec.max_candidates)
                alternative=next((c for c in all_cands if c.target_cell_xy!=current),None)
                if alternative is not None:
                    target=alternative.target_cell_xy;choice['redirected_stagnant']=True
                    if choice['accepted']:
                        accepted-=1
                        fallbacks+=1
                        choice['accepted']=False
                        choice['kind']='accepted_but_redirected'
                        # VLM output was valid, but its suggested target was not executed.
            choice['applied']=False
            log['vlm_decision']=choice
            if target is None:
                status='no_reachable_frontier';log['action']='stop';events.append(log);break
            route=plan_belief_path(snap,current,target,'conservative')
            decision='frontier'
            if route is None:
                status='frontier_routing_failed';log['action']='stop';events.append(log);break
        log.update(decision=decision,target_cell_xy=list(target),route_cells=len(route))
        if len(route)>1 and snap.can_execute_cell(*route[1]):
            if moves>=nav_spec.max_moves:
                status='move_budget_exhausted';log.update(action='stop');events.append(log);break
            next_cell=route[1];nxt=_cell_center(snap.origin,next_cell)
            if abs(next_cell[0]-current[0])+abs(next_cell[1]-current[1])!=1 or not snap.can_execute_segment(pos,nxt):
                status='belief_execution_rejected';log['action']='stop';events.append(log);break
            # PRIVATE simulator safety interlock, not observable to the VLM.
            if not world.free_at(*next_cell):
                status='simulator_safety_interlock';log['action']='stop';events.append(log);break
            if log.get('vlm_decision',{}).get('accepted'):
                log['vlm_decision']['applied']=True
            yaw=_yaw_to_cell(current,next_cell);pos=nxt;track.append(pos);moves+=1;stagnant=0
            log.update(action='move',next_xy=list(pos));events.append(log);continue
        if len(route)>1 and not snap.can_execute_cell(*route[1]):
            angle=_yaw_to_cell(current,route[1]);log['would_cross_unknown']=True
        else:
            angle=_direction_to_unknown(snap,current,goal)
        if angle is None:
            status='stalled_no_observable_frontier';log.update(action='stop');events.append(log);break
        prev_yaw=yaw;yaw=angle;rotations+=1
        if log['newly_known']>0:stagnant=0
        else:stagnant+=1
        log.update(action='rotate_scan_next',next_yaw_deg=round(math.degrees(yaw)%360,8),
                   yaw_changed=abs(((yaw-prev_yaw+math.pi)%(2*math.pi))-math.pi)>1e-9)
        events.append(log)
        if stagnant>=nav_spec.max_stagnant_scans:
            status='stalled_no_new_information';break
    # Independent Phase 3.5 per-scan replay: prove each actually executed edge
    # was observed FREE at the time, not merely FREE in final belief.
    from src.environments.paired_validation import audit_navigation
    replay_result=NavigationResult(success,status,track[0],dest,pos,tuple(track),
                                  scans,moves,rotations,replans,frontier_selections,
                                  float(moves),belief.snapshot(),tuple(events),
                                  nav_spec.frontier_policy,nav_spec.unknown_policy,sensor)
    audit=audit_navigation(world,replay_result)
    return {'phase':'Phase4_E6','mode':'vlm_frontier_guidance_pilot',
            'success':success,'status':status,'start_xy':list(track[0]),'goal_xy':list(dest),
            'final_xy':list(pos),'scans':scans,'moves':moves,'replans':replans,
            'rotations':rotations,'frontier_selections':frontier_selections,
            'travel_distance':float(moves),'vlm_calls':provider_calls,
            'provider_responses':received,'accepted_guidance':accepted,
            'applied_move_guidance_count':sum(bool(e.get('vlm_decision',{}).get('applied')) for e in events),
            'proposal_accepted_count':sum(bool(e.get('vlm_decision',{}).get('proposal_accepted')) for e in events),
            'communication':summarize_navigation_calls(events,'vlm_decision'),
            'fallback_decisions':fallbacks,'used_actual_vlm':bool(received and accepted and client is not None and getattr(client,'is_remote_provider',False)),
            'final_belief_counts':belief.snapshot().counts(),
            'audit':audit,
            'executed_path_xy':[list(p) for p in track],
            'steps':events,'final_belief':belief.snapshot().to_public_dict(),
            'sensor':{'range_cells':sensor.range_cells,'field_of_view_deg':sensor.field_of_view_deg},
            'unknown_policy':nav_spec.unknown_policy,
            'notes':'VLM chooses known-FREE reachable frontier only; planning/execution safety gates stay deterministic'}
