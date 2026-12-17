"""M3 prototype: ONE VLM-suggested free region biases RRT* / Informed RRT*.

This is a full-map, one-shot region bias, NOT a line-for-line reimplementation of
VLM-RRT (which can use tree state and repeated VLM requests).
"""
from __future__ import annotations
import math
import random
import time
from src.planners.rrt_star import RRTStarPlanner
from src.planners.informed_rrt_star import InformedRRTStarPlanner
from src.rendering.vlm_renderer import render_planning_map
from .common import StrategyResult, request_vlm, stable_seed, scalar_metrics, exception_meta, merge_failure
from .parsing import parse_sampling,normalized_to_map
from .classical_baselines import heuristic_sampling_center


class _RegionMixin:
    def __init__(self, *, bias_center=None, bias_radius=1.0, bias_probability=.35, **kwargs):
        super().__init__(**kwargs)
        self.bias_center=bias_center
        self.bias_radius=bias_radius
        self.bias_probability=bias_probability
        if not 0<=bias_probability<1:
            raise ValueError('bias_probability must be in [0,1), retaining uniform exploration')

    def _sample(self, world, rng, start, goal, best_length):
        if self.bias_center is not None and rng.random()<self.bias_probability:
            for _ in range(20):
                p=(rng.gauss(self.bias_center[0],self.bias_radius*.50),
                   rng.gauss(self.bias_center[1],self.bias_radius*.50))
                if not world.free(p): continue
                if math.isfinite(best_length) and self.NAME=='informed_rrt_star':
                    from src.planners.base import dist
                    if dist(start,p)+dist(p,goal)>best_length+1e-8:
                        continue
                return p
        return super()._sample(world,rng,start,goal,best_length)


class GuidedRRTStarPlanner(_RegionMixin,RRTStarPlanner):
    NAME='rrt_star'

class GuidedInformedRRTStarPlanner(_RegionMixin,InformedRRTStarPlanner):
    NAME='informed_rrt_star'


def run_guided_sampling(scenario, *, vlm,alias,prompts,planner_configs,
                        planner='rrt_star', task='Find a collision-free path.',
                        seed=42,bias_probability=.35,image_size=768, prompt_id='guided_sampling_v1', image_artifact_path=None,
                        compare_heuristic_baseline=True):
    if planner not in ('rrt_star','informed_rrt_star'):
        raise ValueError('Only RRT* and Informed RRT* have a safe _sample hook')
    original=(RRTStarPlanner if planner=='rrt_star' else InformedRRTStarPlanner)
    guided=(GuidedRRTStarPlanner if planner=='rrt_star' else GuidedInformedRRTStarPlanner)
    cfg=dict(planner_configs.get(planner,{}))
    cfg.pop('enabled',None)
    seed_used=stable_seed(seed,scenario.scenario_id,planner,'matched_seed')
    begin=time.perf_counter()
    baseline_result=original(**cfg).solve(scenario,seed=seed_used)
    baseline={'planner':planner,'seed':seed_used,'success':baseline_result.success,
       'metrics':scalar_metrics(baseline_result.metrics),'message':baseline_result.message,
       'planning_time_s':baseline_result.stats.get('planning_time_s'),
       'iterations':baseline_result.stats.get('iterations')}
    if compare_heuristic_baseline:
        center=heuristic_sampling_center(scenario)
        if center is not None:
            radius=.12*min(scenario.environment.bounds.maximum[i]-scenario.environment.bounds.minimum[i] for i in range(2))
            start_heuristic=time.perf_counter()
            heuristic_result=guided(bias_center=center,bias_radius=radius,
                bias_probability=bias_probability,**cfg).solve(scenario,seed=seed_used)
            baseline['heuristic_sampling']={
                'success':heuristic_result.success,
                'metrics':scalar_metrics(heuristic_result.metrics),
                'planning_time_s':heuristic_result.stats.get('planning_time_s'),
                'iterations':heuristic_result.stats.get('iterations'),
                'wall_time_s':time.perf_counter()-start_heuristic,
                'bias_center':center,'bias_radius':radius}
        else:
            baseline['heuristic_sampling']={'success':False,'reason':'no_valid_region'}
    img=render_planning_map(scenario,size_px=image_size)
    system,user=prompts.render(prompt_id,task=task)
    vlm_stats={'calls':1,'response_received':False,'parsed':False,'geometry_valid':False,'guidance_attempted':False}
    try:
        response,received_stats=request_vlm(vlm,alias,img,system,user,
                                        image_artifact_path=image_artifact_path)
        vlm_stats.update(received_stats)
        vlm_stats['response_text']=response.text
        center_normalized,radius_normalized=parse_sampling(response.text)
        vlm_stats['parsed']=True
        center=normalized_to_map(scenario,center_normalized)
        bounds=scenario.environment.bounds
        shortest_side=min(bounds.maximum[i]-bounds.minimum[i] for i in range(2))
        radius=radius_normalized*shortest_side
        # Proposal free-space check: no pushing invalid center into random region.
        from src.planners.base import CollisionWorld
        if not CollisionWorld(scenario).free(center):
            raise ValueError('sampling_center_collides')
        vlm_stats['geometry_valid']=True
    except Exception as exc:
        merge_failure(vlm_stats,exc,'proposal' if vlm_stats['response_received'] else 'request')
        return StrategyResult('guided_sampling',baseline_result.success,
           path=baseline_result.path if baseline_result.success else [],
           metrics=baseline_result.metrics if baseline_result.success else {},
           baseline=baseline,vlm=vlm_stats,
           stats={'vlm_contribution_accepted':False,'fallback_used':bool(baseline_result.success),
                  'total_wall_s':time.perf_counter()-begin},
           message='baseline_fallback:invalid_or_failed_sampling_proposal')
    vlm_stats['guidance_attempted']=True
    try:
        result=guided(bias_center=center,bias_radius=radius,
             bias_probability=bias_probability,**cfg).solve(scenario,seed=seed_used)
    except Exception as exc:
        result=None
        merge_failure(vlm_stats,exc,'planner')
    if result is not None and result.success:
        return StrategyResult('guided_sampling',True,path=result.path,metrics=result.metrics,
           baseline=baseline,vlm=vlm_stats,
           stats={'vlm_contribution_accepted':True,'fallback_used':False,'seed':seed_used,
             'iterations':result.stats.get('iterations'),'planning_time_s':result.stats.get('planning_time_s'),
             'bias_center':center,'bias_radius':radius,'bias_probability':bias_probability,
             'total_wall_s':time.perf_counter()-begin},message='ok')
    return StrategyResult('guided_sampling',baseline_result.success,
        path=baseline_result.path if baseline_result.success else [],
        metrics=baseline_result.metrics if baseline_result.success else {},
        baseline=baseline,vlm=vlm_stats,
        stats={'vlm_contribution_accepted':False,'fallback_used':bool(baseline_result.success),
               'seed':seed_used,'total_wall_s':time.perf_counter()-begin},
        message='baseline_fallback:guided_planner_failed')
