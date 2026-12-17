"""Central semantic contract. No mutation of the planner result required."""
METRICS_VERSION='2.0'
METRIC_UNITS={
 'length':'map_unit', 'length_ratio_euclidean':'dimensionless',
 'clearance_minimum':'map_unit', 'clearance_average':'map_unit',
 'clearance_maximum':'map_unit', 'clearance_p05':'map_unit',
 'turning_total_turn_rad':'rad', 'turning_maximum_angle_rad':'rad',
 'turning_sharp_turn_count':'count', 'smoothness_cost':'rad (legacy)',
 'patheval_smoothness_deg':'degree', 'turn_squared_cost_rad2':'rad^2',
 'rotation_abs_rad':'rad', 'energy_cost_proxy':'relative cost (uncalibrated)',
 'energy_j':'J (null without calibration)', 'planning_time_s':'s',
 'execution_time_s':'s (kinematic estimate)',
}
