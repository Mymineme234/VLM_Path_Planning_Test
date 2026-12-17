"""Second-pass validation at a tighter sampling step than the planner.

This is NOT a mathematically exact continuous collision certificate; it uses
CollisionWorld geometry with a finer step. Never claim complete coverage.
"""
from __future__ import annotations
from src.planners.base import CollisionWorld, dist

def validate_path(path, scenario, *, sample_step=0.10):
    if len(path)<2:
        return False,'EMPTY_PATH'
    a=tuple(map(float,scenario.start.position[:2]))
    b=tuple(map(float,scenario.goal.position[:2]))
    if dist(path[0],a)>1e-8 or dist(path[-1],b)>1e-8:
        return False,'WRONG_ENDPOINTS'
    world=CollisionWorld(scenario,sample_step=sample_step)
    for index,(p,q) in enumerate(zip(path,path[1:])):
        if not world.segment_free(p,q):
            return False,f'COLLISION_SEGMENT_{index}'
    return True,'VALID_SAMPLED'
