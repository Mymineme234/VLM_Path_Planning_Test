"""Metrics v2 CSV adapter; keeps all v1 column names for notebooks."""
from __future__ import annotations
from .metric_schema import METRICS_VERSION

def failure_status(result):
    if result.success: return 'SUCCESS'
    msg=str(result.message or '').lower()
    if any(t in msg for t in ('start or goal intersects', 'start and goal coincide')):
        return 'INVALID_INPUT'
    if 'unsupported' in msg or 'notimplementederror' in msg or 'requires se(2)' in msg:
        return 'UNSUPPORTED'
    if any(t in msg for t in ('colliding segment','collision_segment','independent validation failed','wrong endpoints')):
        return 'INVALID_PATH'
    if any(t in msg for t in ('no path found', 'search budget', 'budget exhausted')):
        return 'NO_PATH_WITHIN_BUDGET'
    return 'RUNTIME_OR_OTHER_ERROR'

def result_row(result, **identifiers):
    q=result.metrics or {}; a=q.get('robot_aware',{})
    clear=q.get('clearance',{});turn=q.get('turning',{});smooth=q.get('smoothness',{})
    status=failure_status(result)
    row={
        'metrics_version':METRICS_VERSION,
        'success':int(result.success),
        'outcome_status':status,
        'valid_supported_attempt':int(status not in ('INVALID_INPUT','UNSUPPORTED')),
        'path_validity':q.get('path_validity'),
        'length':q.get('length'),
        'length_ratio_euclidean':q.get('length_ratio_euclidean'),
        'path_waypoint_count':q.get('path_waypoint_count'),
        'path_segment_count':q.get('path_segment_count'),
        'path_units':identifiers.get('path_units','map_unit'),
        'clearance_minimum':clear.get('minimum'),
        'clearance_average':clear.get('average'),
        'clearance_maximum':clear.get('maximum'),
        'clearance_p05':clear.get('p05'),
        'clearance_sampling_step':clear.get('sampling_step'),
        'temporal_min_clearance':q.get('temporal_min_clearance'),
        'turning_maximum_angle_rad':turn.get('maximum_angle'),
        'turning_total_turn_rad':turn.get('total_turn'),
        'turning_sharp_turn_count':turn.get('sharp_turn_count'),
        'smoothness_cost':smooth.get('smoothness_cost'), # v1 alias
        'patheval_smoothness_deg':smooth.get('patheval_smoothness_deg'),
        'turn_squared_cost_rad2':smooth.get('turn_squared_cost_rad2'),
        'planning_time_s':result.stats.get('planning_time_s'),
        'search_time_s':result.stats.get('search_time_s'),
        'evaluation_time_s':result.stats.get('evaluation_time_s'),
        'iterations':result.stats.get('iterations'),
        'nodes_expanded':result.stats.get('expanded'),
        'nodes':result.stats.get('nodes'),
        'neighbor_backend':result.stats.get('neighbor_backend'),
        'forward_distance':a.get('forward_distance'),
        'reverse_distance':a.get('reverse_distance'),
        'direction_switch_count':a.get('direction_switch_count'),
        'rotation_abs_rad':a.get('rotation_abs_rad'),
        'execution_time_s':a.get('execution_time_s'),
        'energy_cost_proxy':a.get('energy_cost_proxy'),
        'energy_j':a.get('energy_j'),
        'energy_calibrated':a.get('energy_calibrated'),
        'energy_model_id':'simple_proxy_v1',
        'goal_position_error':a.get('goal_position_error'),
        'goal_orientation_error_rad':a.get('goal_orientation_error_rad'),
        'replanning_count':result.stats.get('replanning_count',0),
        'dynamic_collision_count':result.stats.get('dynamic_collision_count',0),
        'blocked_motion_prevented_count':result.stats.get('blocked_motion_prevented_count',0),
        'task_success':result.stats.get('task_success',int(result.success)),
        'total_runtime_s':result.stats.get('total_runtime_s',result.stats.get('planning_time_s')),
        'message':result.message,
    }
    return {**identifiers,**row}
