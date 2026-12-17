"""Reactive online benchmark: snapshot planning + sensing/replanning.

Not a time-optimal dynamic planner and not a raycast/SLAM sensor simulator.
Reports executed collision-free motion and closed-loop task completion.
"""
from __future__ import annotations

import copy
import math
import time

from src.planners.base import PlanResult, CollisionWorld, dist, motion_profile, path_metrics
from src.environments.obstacles import snapshot


def online_run(planner, scenario, *, seed: int=42, dt: float=0.8,
               max_steps: int=250, replan_interval: int=8,
               max_replans: int=65, sensor_range: float | None=None,
               sensor_fov: float | None=None) -> PlanResult:
    """Execute waypoint motions with repeated observations.

    Uses conservative collision checks of the true instantaneous world before
    each move. Snapshot planners do NOT predict future obstacle trajectories.
    """
    t0=time.perf_counter()
    answer=PlanResult(planner.NAME,scenario.scenario_id)
    robot=scenario.robot
    if robot.min_turning_radius>0:
        answer.message='Unsupported: online baseline assumes in-place turns (turning radius 0)'
        return answer
    if robot.perception_mode=='limited' and scenario.environment.metadata.get('planning_grid_path'):
        answer.message='Unsupported: raster limited perception requires occupancy belief-map module'
        return answer
    if not robot.allow_forward or robot.max_forward_speed<=0:
        answer.message='Unsupported: online executor requires forward motion'
        return answer
    current=tuple(scenario.start.position[:2]); goal=tuple(scenario.goal.position[:2])
    yaw=float(scenario.start.yaw or 0.0)
    clock=0.; planned=[]; path=[current]; replans=0; total_plan_time=0.; collisions_avoided=0; waypoint_idx=1
    temporal_clearance=[]
    active_plan=False; steps=0

    for step in range(max_steps):
        steps=step+1
        if dist(current,goal) <= float(robot.metadata.get('goal',{}).get('position_tolerance',0.2)):
            break
        if not active_plan or step % replan_interval==0:
            if replans >= max_replans:
                answer.message='Replanning budget exhausted'
                break
            local=snapshot(scenario,clock,
                location=current if robot.perception_mode=='limited' else None,
                visible_range=(sensor_range or robot.perception_range) if robot.perception_mode=='limited' else None,
                yaw=yaw, fov=sensor_fov or robot.field_of_view)
            local.start=copy.copy(scenario.start);local.start.position=list(current);local.start.yaw=yaw
            # Disable guard for the *local* frozen full-map geometric solve.
            local.robot=copy.copy(robot);local.robot.perception_mode='full_map'
            if dist(current,goal)<1e-8:
                break
            proposed=planner.solve(local,seed=seed+replans)
            replans+=1;total_plan_time+=proposed.stats.get('planning_time_s',0.)
            if proposed.success:
                planned=proposed.path; waypoint_idx=1;active_plan=True
            else:
                # Wait a step for moving obstacle to clear; limited sensing changes over time.
                active_plan=False;clock+=dt
                continue
        # Move one bounded step along the proposed geometric polyline.
        budget=robot.max_forward_speed*dt
        candidate=current
        while budget>1e-8 and waypoint_idx<len(planned):
            dest=planned[waypoint_idx]
            remaining=dist(candidate,dest)
            if remaining < 1e-8:
                waypoint_idx+=1;continue
            amount=min(budget,remaining,0.5)  # <=0.5 map units for temporal checks
            next_pos=(candidate[0]+(dest[0]-candidate[0])*amount/remaining,
                      candidate[1]+(dest[1]-candidate[1])*amount/remaining)
            next_time=clock+dt*(robot.max_forward_speed*dt-budget+amount)/(robot.max_forward_speed*dt)
            true_world=snapshot(scenario,next_time)
            collision=CollisionWorld(true_world,sample_step=0.15)
            if not collision.segment_free(candidate,next_pos):
                collisions_avoided+=1;active_plan=False;break
            temporal_clearance.append(collision.clearance(next_pos))
            yaw=math.atan2(next_pos[1]-candidate[1],next_pos[0]-candidate[0])
            candidate=next_pos
            if amount >= remaining-1e-8:
                waypoint_idx+=1
            budget-=amount
        if dist(current,candidate)>1e-8:
            current=candidate;path.append(current)
        clock+=dt
        if waypoint_idx>=len(planned):
            active_plan=False
    reached=dist(current,goal)<=float(robot.metadata.get('goal',{}).get('position_tolerance',0.2))
    if reached and dist(current,goal)>1e-8:
        # Store goal as endpoint only if final straight segment is truly collision-free.
        true_world=CollisionWorld(snapshot(scenario,clock))
        if true_world.segment_free(current,goal):
            path.append(goal);current=goal
        else:
            reached=False
    answer.success=reached
    answer.stats={'seed':seed, 'steps':steps, 'replanning_count':replans,
        'dynamic_collision_count':0, 'blocked_motion_prevented_count':collisions_avoided, 'planning_time_s':total_plan_time,
        'total_runtime_s':time.perf_counter()-t0,'task_success':int(reached),
        'simulation_time_s':clock}
    answer.path=path
    if reached and len(path)>1:
        try:
            # Ex-post quality of the executed path: static obstacles / at final time.
            final_state=snapshot(scenario,clock)
            profile_env=copy.copy(scenario);profile_env.environment=final_state.environment
            _,m=motion_profile(path,profile_env)
            answer.metrics=path_metrics(path,CollisionWorld(final_state))
            # Last-frame obstacle clearance is NOT temporal clearance.
            answer.metrics['clearance']={'minimum':None,'average':None,'maximum':None}
            answer.metrics['temporal_min_clearance']=min(temporal_clearance,default=None)
            answer.metrics['robot_aware']=m
        except (ValueError,RuntimeError) as exc:
            answer.success=False;answer.message=f'Post-evaluation failed: {exc}'
    if not answer.message:
        answer.message='ok (reactive snapshot baseline)' if answer.success else 'Goal not reached within online budget'
    return answer
