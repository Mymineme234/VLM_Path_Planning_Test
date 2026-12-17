"""M1: VLM as path *selector*; planners generate every candidate, never VLM.

Selection is scored against the metric oracle among exactly the shown candidates.
No PathEval ground-truth answer or measured descriptors appear in the VLM prompt.
"""
from __future__ import annotations
import math
import time
from src.vlm.parser import parse_path_choice
from src.rendering.vlm_renderer import render_planning_map
from src.planners import create_planner
from .common import StrategyResult, planner_metrics, request_vlm, stable_seed, verify_and_measure, exception_meta

TASKS={
    'shortest':'Select the path with the SHORTEST geometric length.',
    'safest':'Select the path with the LARGEST minimum obstacle clearance.',
    'smoothest':'Select the path with the LOWEST total absolute turning angle.',
}


def _score(metrics, task):
    if task=='shortest': return -float(metrics['length'])
    if task=='safest': return float(metrics['clearance']['minimum'])
    if task=='smoothest': return -float(metrics['turning']['total_turn'])
    raise ValueError(f'Unknown task {task!r}')


def _path_signature(path, n=13):
    from src.planners.base import dist
    segments=[dist(a,b) for a,b in zip(path,path[1:])]
    length=sum(segments)
    if length<1e-12: return tuple(path[0] for _ in range(n))
    out=[]
    for k in range(n):
        s=length*k/(n-1)
        for (a,b), d in zip(zip(path,path[1:]), segments):
            if s<=d+1e-10:
                t=min(1.0,s/d) if d>1e-12 else 0
                out.append((a[0]*(1-t)+b[0]*t,a[1]*(1-t)+b[1]*t));break
            s-=d
        else: out.append(path[-1])
    return out


def _diversity(a,b):
    from src.planners.base import dist
    pa=_path_signature(a);pb=_path_signature(b)
    return sum(dist(x,y) for x,y in zip(pa,pb))/len(pa)


def generate_candidates(scenario, planner_configs:dict, names:list[str], seed:int):
    records=[]
    for name in names:
        cfg=planner_configs.get(name,{})
        if cfg.get('enabled') is False: continue
        started=time.perf_counter()
        try:
            result=create_planner(name,cfg).solve(scenario,seed=stable_seed(seed,scenario.scenario_id,name))
            if result.success:
                # Independently validate before presenting any planner output to a VLM.
                verified_path,verified_metrics,_=verify_and_measure(scenario,result.path)
                result.path=verified_path
                result.metrics=verified_metrics
            records.append({'planner':name,'success':result.success,
                'path':result.path if result.success else [],
                'metrics':result.metrics if result.success else {},
                'stats':result.stats,'message':result.message,
                'wall_time_s':time.perf_counter()-started})
        except (RuntimeError,ValueError,KeyError,TypeError) as exc:
            records.append({'planner':name,'success':False,'path':[],
                'metrics':{},'stats':{},'message':f'{type(exc).__name__}: {exc}',
                'wall_time_s':time.perf_counter()-started})
    return records


def pick_diverse_pair(candidates, *, min_diversity=.25):
    valid=[c for c in candidates if c['success']]
    if len(valid)<2: return None
    pairs=[(_diversity(a['path'],b['path']),a,b) for i,a in enumerate(valid) for b in valid[i+1:]]
    best=max(pairs,key=lambda t:t[0])
    if best[0] < min_diversity: return None
    return best


def run_ranking(scenario, *, vlm, alias:str, prompts, planner_configs,
                planners:list[str], task='shortest', seed=42, min_diversity=.25,
                min_score_gap=1e-4, image_size=768, prompt_id='ranking_v1', image_artifact_path=None) -> StrategyResult:
    t0=time.perf_counter()
    candidates=generate_candidates(scenario,planner_configs,planners,seed)
    chosen=pick_diverse_pair(candidates,min_diversity=min_diversity)
    base={'candidates_total':len(candidates),'candidates_success':sum(c['success'] for c in candidates),
          'candidate_planners':[{'name':c['planner'],'success':c['success'],'message':c['message']} for c in candidates],
          'generation_time_s':time.perf_counter()-t0}
    if chosen is None:
        return StrategyResult('candidate_ranking',False,baseline=base,message='insufficient_diverse_valid_candidates')
    divergence,a,b=chosen
    # Deterministic randomized presentation order prevents systematic path-position confounds.
    if stable_seed(seed,scenario.scenario_id,'presentation') % 2:
        a,b=b,a
    try:
        scores=[_score(a['metrics'],task),_score(b['metrics'],task)]
        if not all(math.isfinite(x) for x in scores):raise ValueError('nonfinite_metric')
    except (TypeError,ValueError,KeyError):
        return StrategyResult('candidate_ranking',False,baseline=base,message='oracle_metric_unavailable')
    score_gap=abs(scores[0]-scores[1])
    tolerance=min_score_gap*max(1.,abs(scores[0]),abs(scores[1]))
    base.update({'shown_planners':[a['planner'],b['planner']], 'shown_paths':[a['path'],b['path']],
                 'scores':scores,'diversity_map_units':divergence,'score_gap':score_gap,
                 'oracle_selected':1 if scores[0]>scores[1] else 2})
    if score_gap<=tolerance:
        return StrategyResult('candidate_ranking',False,baseline=base,message='oracle_metric_tie')
    image=render_planning_map(scenario,paths=[a['path'],b['path']],size_px=image_size)
    sys_prompt,user_prompt=prompts.render(prompt_id,task=TASKS[task])
    try:
        response,vlm_stats=request_vlm(vlm,alias,image,sys_prompt,user_prompt,
                                       image_artifact_path=image_artifact_path)
    except Exception as exc:
        failure=exception_meta(exc)
        # Count a logical API call even when a provider lacks attempt metadata.
        failure.update(calls=1,response_received=False,failure_stage='request')
        return StrategyResult('candidate_ranking',False,baseline=base,vlm=failure,message='vlm_request_failed')
    try:
        pred=parse_path_choice(response.text)
    except Exception as exc:
        return StrategyResult('candidate_ranking',False,baseline=base,
           vlm={**vlm_stats,'valid_response':False,'response_text':response.text,
                'parser_error':str(exc)[:160]},message='invalid_vlm_selection')
    base['oracle_correct']=pred.valid and pred.selected_path==base['oracle_selected']
    base['selected_candidate_metrics']= [a['metrics'],b['metrics']][pred.selected_path-1] if pred.valid else {}
    base['oracle_candidate_metrics']= [a['metrics'],b['metrics']][base['oracle_selected']-1]
    if pred.valid:
        chosen_candidate=[a,b][pred.selected_path-1]
        regret=max(scores)-scores[pred.selected_path-1]
        base['oracle_regret']=regret
        base['random_expected_regret']=max(scores)-sum(scores)/2
        return StrategyResult('candidate_ranking',True,path=chosen_candidate['path'],
            metrics=chosen_candidate['metrics'],selected=pred.selected_path,baseline=base,
            vlm={**vlm_stats,'valid_response':True,'parsed_choice':pred.selected_path,
                 'explanation':pred.explanation,'response_text':response.text},message='ok')
    return StrategyResult('candidate_ranking',False,baseline=base,
        vlm={**vlm_stats,'valid_response':False,'parser_error':pred.error},message='invalid_vlm_selection')
