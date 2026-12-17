"""M2: constrained VLM waypoints + planner connection + independent global validation.

Fallback is explicit and NEVER counted as VLM-assisted path success.
"""
from __future__ import annotations
import math
import time
from src.planners import create_planner
from src.planners.base import CollisionWorld, dist
from src.rendering.vlm_renderer import render_planning_map
from .common import StrategyResult, request_vlm, stable_seed, verify_and_measure, segment_scenario, scalar_metrics, exception_meta, merge_failure
from .parsing import normalized_points, normalized_to_map
from .classical_baselines import heuristic_subgoal_baseline


def run_subgoals(scenario, *, vlm,alias,prompts,planner_configs, planner='theta_star',
                 task='Reach the red goal safely.',seed=42, max_waypoints=3,
                 fallback_on_failure=True, image_size=768, prompt_id='subgoal_v1', image_artifact_path=None,
                 compare_heuristic_baseline=True):
    t0=time.perf_counter()
    config=planner_configs.get(planner,{})
    def solve(a,b,tag):
        return create_planner(planner,config).solve(segment_scenario(scenario,a,b),
          seed=stable_seed(seed,scenario.scenario_id,planner,tag))
    start=tuple(scenario.start.position);goal=tuple(scenario.goal.position)
    base_result=solve(start,goal,'baseline')
    baseline={'planner':planner,'success':base_result.success,
              'metrics':scalar_metrics(base_result.metrics),'message':base_result.message,
              'planning_time_s':base_result.stats.get('planning_time_s')}
    if compare_heuristic_baseline:
        baseline['heuristic_subgoal']=heuristic_subgoal_baseline(
            scenario,planner_configs,planner,seed)
    image=render_planning_map(scenario,size_px=image_size)
    system,user=prompts.render(prompt_id,task=task)
    vlm_stats={'calls':1,'response_received':False,'parsed':False,'geometry_valid':False,'guidance_attempted':False};proposal=[];status=''
    try:
        response,received_stats=request_vlm(vlm,alias,image,system,user,
                                       image_artifact_path=image_artifact_path)
        vlm_stats.update(received_stats)
        vlm_stats['response_text']=response.text
        normalized=normalized_points(response.text,max_points=max_waypoints)
        vlm_stats['parsed']=True
        proposal=[normalized_to_map(scenario,p) for p in normalized]
        world=CollisionWorld(scenario)
        if any(not world.free(p) for p in proposal): raise ValueError('waypoint_in_obstacle_or_outside')
        if any(dist(a,b)<1e-6 for a,b in zip([start]+proposal,proposal+[goal])):
            raise ValueError('repeated_or_endpoint_waypoint')
        vlm_stats['geometry_valid']=True
        if not proposal: status='no_subgoals_proposed'
    except Exception as exc:
        stage='proposal' if vlm_stats['response_received'] else 'request'
        merge_failure(vlm_stats,exc,stage)
        status='invalid_vlm_proposal' if stage=='proposal' else 'vlm_request_failed'
        proposal=[]
    combined=[];segments=[];integrated_path=None;integrated_metrics={}
    if proposal:
        vlm_stats['guidance_attempted']=True
        for k,(a,b) in enumerate(zip([start]+proposal,proposal+[goal])):
            try:
                sub=solve(a,b,f'segment{k}')
            except Exception as exc:
                merge_failure(vlm_stats,exc,'planner')
                status='subgoal_segment_failed';break
            segments.append({'index':k,'success':sub.success,'message':sub.message,
                             'planning_time_s':sub.stats.get('planning_time_s')})
            if not sub.success:
                status='subgoal_segment_failed';break
            combined.extend(sub.path if not combined else sub.path[1:])
        else:
            try:
                integrated_path,integrated_metrics,_=verify_and_measure(scenario,combined)
                status='vlm_path_accepted'
            except ValueError as exc:
                status='integrated_path_invalid'
                vlm_stats.update({'validation_error':str(exc)[:150]})
    if status=='vlm_path_accepted':
        return StrategyResult('subgoal_guidance',True,path=integrated_path,
           metrics=integrated_metrics,baseline=baseline,vlm=vlm_stats,
           stats={'vlm_contribution_accepted':True,'fallback_used':False,
                  'waypoints':proposal,'segments':segments,'total_wall_s':time.perf_counter()-t0},message=status)
    if fallback_on_failure and base_result.success:
        return StrategyResult('subgoal_guidance',True,path=base_result.path,metrics=base_result.metrics,
            baseline=baseline,vlm=vlm_stats,stats={'vlm_contribution_accepted':False,
              'fallback_used':True,'waypoints':proposal,'segments':segments,
              'total_wall_s':time.perf_counter()-t0},message=f'baseline_fallback:{status}')
    return StrategyResult('subgoal_guidance',False,baseline=baseline,vlm=vlm_stats,
        stats={'vlm_contribution_accepted':False,'fallback_used':False,
          'waypoints':proposal,'segments':segments,'total_wall_s':time.perf_counter()-t0},message=status)
