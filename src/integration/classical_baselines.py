"""Deterministic non-VLM baselines for M2 (subgoals) and M3 (sampling bias).

They are intentionally simple, reproducible baselines rather than a claim of
optimal geometric subgoal placement. All proposed points are verified with the
same CollisionWorld and accepted paths by independent validation.
"""
from __future__ import annotations

import time
from src.planners.base import CollisionWorld
from .common import scalar_metrics, segment_scenario, stable_seed, verify_and_measure
from src.planners import create_planner


def candidate_free_regions(scenario):
    """Provide deterministic, map-relative probe points without model output."""
    bounds=scenario.environment.bounds
    start=scenario.start.position; goal=scenario.goal.position
    midx=(start[0]+goal[0])*.5
    midy=(start[1]+goal[1])*.5
    dx=bounds.maximum[0]-bounds.minimum[0]
    dy=bounds.maximum[1]-bounds.minimum[1]
    offsets=[(0.,0.),(0.,.15*dy),(0.,-.15*dy),(.15*dx,0.),(-.15*dx,0.),
             (.15*dx,.15*dy),(-.15*dx,-.15*dy),(.15*dx,-.15*dy),(-.15*dx,.15*dy)]
    world=CollisionWorld(scenario)
    for ox,oy in offsets:
        p=(midx+ox,midy+oy)
        if world.free(p):
            yield p


def heuristic_subgoal_baseline(scenario, planner_configs, planner: str, seed: int, *, max_regions=5):
    """Try a small fixed set of free-space subgoals, retaining shortest feasible.

    Comparison is conservative: the direct-start-to-goal baseline is reported
    elsewhere, while this tests whether VLM regions outperform a simple spatial
    bias with the same classical planner.
    """
    cfg=planner_configs.get(planner,{})
    start=tuple(scenario.start.position)
    goal=tuple(scenario.goal.position)
    begin=time.perf_counter()
    best=None; tries=0
    for p in candidate_free_regions(scenario):
        if tries>=max_regions: break
        tries+=1
        parts=[]; failed=False
        for idx,(a,b) in enumerate(((start,p),(p,goal))):
            model=create_planner(planner,cfg)
            result=model.solve(segment_scenario(scenario,a,b),
               seed=stable_seed(seed,scenario.scenario_id,planner,'heuristic',tries,idx))
            if not result.success:
                failed=True;break
            parts.extend(result.path if idx==0 else result.path[1:])
        if failed: continue
        try:
            path,metrics,_=verify_and_measure(scenario,parts)
        except ValueError:
            continue
        if best is None or metrics['length']<best['metrics']['length']:
            best={'path':path,'metrics':metrics,'point':p}
    return {
        'success': best is not None,
        'length':best['metrics']['length'] if best else None,
        'metrics':scalar_metrics(best['metrics']) if best else {},
        'subgoal':list(best['point']) if best else None,
        'candidate_regions_tested':tries,
        'wall_time_s':time.perf_counter()-begin,
    }


def heuristic_sampling_center(scenario):
    """Simple midpoint-biased search; never uses visual reasoning or API."""
    return next(candidate_free_regions(scenario),None)
