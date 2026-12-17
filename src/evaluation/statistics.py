"""Complete, failure-aware descriptive statistics for benchmark metrics v2.

The wide summary preserves all legacy summary.csv columns. In addition it reports
per-metric distribution statistics and observation coverage for every numeric
metric emitted by evaluation.metrics.result_row().

Scope:
  *_success: only successfully planned/executed paths (path quality and robot metrics).
  *_all: every trial, including failures (planning effort and online diagnostics).

A missing measurement is never silently replaced by zero. ``n`` and ``coverage``
indicate how many runs actually supplied a value.
"""
from __future__ import annotations

import json
import numpy as np
import pandas as pd

GROUP_KEYS = ['dataset', 'family', 'mode', 'robot_profile', 'planner']

# Raw fields from metrics.result_row() and path_quality.path_metrics().
# Path-dependent quantities are meaningful only when a solution succeeded.
PATH_METRICS = (
    'length',
    'length_ratio_euclidean',
    'path_waypoint_count',
    'path_segment_count',
    'clearance_minimum',
    'clearance_average',
    'clearance_maximum',
    'clearance_p05',
    'clearance_sampling_step',
    'temporal_min_clearance',
    'turning_maximum_angle_rad',
    'turning_total_turn_rad',
    'turning_sharp_turn_count',
    'smoothness_cost',
    'patheval_smoothness_deg',
    'turn_squared_cost_rad2',
    'forward_distance',
    'reverse_distance',
    'direction_switch_count',
    'rotation_abs_rad',
    'execution_time_s',
    'energy_cost_proxy',
    'energy_j',
    'energy_calibrated',
    'goal_position_error',
    'goal_orientation_error_rad',
)

# Cost/work/diagnostic metrics are measured for ALL trials, including failures.
# Also summarize them for successful runs, enabling like-for-like comparison.
ATTEMPT_METRICS = (
    'planning_time_s',
    'search_time_s',
    'evaluation_time_s',
    'iterations',
    'nodes_expanded',
    'nodes',
    'replanning_count',
    'dynamic_collision_count',
    'blocked_motion_prevented_count',
    'task_success',
    'total_runtime_s',
)

NUMERIC_METRICS = PATH_METRICS + ATTEMPT_METRICS
CATEGORICAL_METRICS = (
    'outcome_status', 'path_validity', 'neighbor_backend',
    'energy_model_id', 'metrics_version', 'path_units',
)

# Summation is meaningful for additive totals, but not, for example, turning
# angles, modelled energy per path, clearance or success probabilities.
ADDITIVE_METRICS = frozenset((
    'path_waypoint_count', 'path_segment_count', 'turning_sharp_turn_count',
    'direction_switch_count', 'iterations', 'nodes_expanded', 'nodes',
    'replanning_count', 'dynamic_collision_count',
    'blocked_motion_prevented_count', 'task_success',
    'planning_time_s', 'search_time_s', 'evaluation_time_s', 'total_runtime_s',
))

STATS = ('n', 'coverage', 'nonfinite_count', 'mean', 'median', 'std', 'min', 'max',
         'p05', 'p25', 'p75', 'p90', 'p95', 'sum')
QUANTILES = {'p05': 0.05, 'p25': 0.25, 'p75': 0.75,
             'p90': 0.90, 'p95': 0.95}
OUTCOMES = (
    'SUCCESS', 'INVALID_INPUT', 'UNSUPPORTED', 'NO_PATH_WITHIN_BUDGET',
    'INVALID_PATH', 'RUNTIME_OR_OTHER_ERROR',
)


def _numbers(frame: pd.DataFrame, name: str) -> pd.Series:
    """Numeric metric from CSV or an all-NaN series for a missing old column."""
    if name not in frame.columns:
        return pd.Series(float('nan'), index=frame.index, dtype='float64')
    col = frame[name]
    # Handle bool / nullable bool and numeric data read from raw_runs.csv.
    if pd.api.types.is_bool_dtype(col):
        return col.astype('Float64').astype('float64')
    converted = pd.to_numeric(col, errors='coerce')
    # Some older CSVs contain literal 'True'/'False' instead of 1/0.
    if name == 'energy_calibrated':
        labels = col.astype('string').str.strip().str.lower()
        converted = converted.mask(labels.eq('true').fillna(False), 1.0)
        converted = converted.mask(labels.eq('false').fillna(False), 0.0)
    return converted


def _mask(frame: pd.DataFrame, name: str, *, default: bool = False) -> pd.Series:
    """CSV-safe boolean parse: NaN and the string 'False' must not be True."""
    if name not in frame:
        return pd.Series(default, index=frame.index, dtype=bool)
    col = frame[name]
    if pd.api.types.is_bool_dtype(col):
        return col.fillna(False).astype(bool)
    numeric = pd.to_numeric(col, errors='coerce')
    normalized = col.astype('string').str.strip().str.lower()
    return (numeric.eq(1) | normalized.isin(('true', 'yes', 'y'))).fillna(False)


def _distribution(frame: pd.DataFrame, name: str) -> dict:
    """Describe observed values only; preserve denominator via ``coverage``."""
    numeric = _numbers(frame, name)
    numeric_values = numeric.to_numpy(dtype='float64', na_value=np.nan)
    nonfinite_count = int(np.isinf(numeric_values).sum())
    series = pd.Series(numeric_values[np.isfinite(numeric_values)])
    n = int(series.size)
    result = {'n': n, 'coverage': n / len(frame) if len(frame) else float('nan'),
              'nonfinite_count': nonfinite_count}
    if not n:
        result.update({key: float('nan') for key in STATS
                       if key not in ('n', 'coverage', 'nonfinite_count')})
        return result
    quantiles = series.quantile(list(QUANTILES.values()))
    result.update(
        mean=float(series.mean()),
        median=float(series.median()),
        std=float(series.std(ddof=1)) if n > 1 else float('nan'),
        min=float(series.min()),
        max=float(series.max()),
        **{key: float(quantiles.loc[q]) for key, q in QUANTILES.items()},
        sum=float(series.sum()) if name in ADDITIVE_METRICS else float('nan'),
    )
    return result


def _category_counts(frame: pd.DataFrame, name: str) -> dict[str, int]:
    if name not in frame:
        return {}
    items = frame[name].dropna().astype(str)
    # Include the raw category label; don't normalize statuses or change units.
    counts = items.value_counts(dropna=False)
    return {str(label): int(count) for label, count in counts.items()}


def _set_category_stats(row: dict, frame: pd.DataFrame, name: str) -> None:
    counts = _category_counts(frame, name)
    row[name + '_counts_json'] = json.dumps(counts, ensure_ascii=False, sort_keys=True)
    row[name + '_unique_count'] = len(counts)
    row[name + '_reported_count'] = int(sum(counts.values()))
    row[name + '_missing_count'] = len(frame) - int(sum(counts.values()))
    row[name + '_mode'] = (max(sorted(counts), key=lambda k: counts[k])
                           if counts else None)


def _add_metric(row: dict, frame: pd.DataFrame, name: str, scope: str) -> None:
    stats = _distribution(frame, name)
    for stat_name, value in stats.items():
        row[f'{name}_{stat_name}_{scope}'] = value


def summarize(data: pd.DataFrame) -> pd.DataFrame:
    """Wide summary (one row per group), including all metrics in result_row.

    Rates and attempt-level timing use ALL trials; path-quality/robot-aware
    measures use SUCCESSFUL trials. Missing values remain NaN, with an ``n``
    and ``coverage`` for every metric/scope. The legacy summary statistics
    are kept under their original names.
    """
    if data.empty:
        return pd.DataFrame()
    missing_group = [key for key in GROUP_KEYS if key not in data.columns]
    if missing_group:
        raise ValueError(f'Missing benchmark grouping columns: {missing_group}')

    rows = []
    for index, sub in data.groupby(GROUP_KEYS, dropna=False, sort=False):
        success_mask = _mask(sub, 'success')
        eligible_mask = (_mask(sub, 'valid_supported_attempt')
                         if 'valid_supported_attempt' in sub else
                         pd.Series(True, index=sub.index, dtype=bool))
        successes = sub.loc[success_mask]
        eligible_successes = int((success_mask & eligible_mask).sum())

        row = dict(zip(GROUP_KEYS, index))
        row.update(
            trials=int(len(sub)),
            successes=int(len(successes)),
            valid_supported_trials=int(eligible_mask.sum()),
            success_rate=float(success_mask.mean()),
            success_rate_valid_supported=(
                eligible_successes / int(eligible_mask.sum())
                if eligible_mask.any() else float('nan')
            ),
        )

        for name in PATH_METRICS:
            _add_metric(row, successes, name, 'success')
        for name in ATTEMPT_METRICS:
            _add_metric(row, sub, name, 'all')
            _add_metric(row, successes, name, 'success')
        for name in CATEGORICAL_METRICS:
            _set_category_stats(row, sub, name)

        outcome_counts = _category_counts(sub, 'outcome_status')
        for status in OUTCOMES:
            row['count_' + status.lower()] = outcome_counts.get(status, 0)
        row['count_unknown_outcome_status'] = (
            sum(count for k, count in outcome_counts.items() if k not in OUTCOMES)
            + row['outcome_status_missing_count']
        )

        # Detect mixed path-length units rather than hiding a compatibility issue.
        row['mixed_path_units'] = int(row['path_units_unique_count'] > 1)

        # v1/v2 public summary aliases used by existing reports/notebooks.
        row.update(
            planning_time_median_s=row['planning_time_s_median_all'],
            planning_time_p90_s=row['planning_time_s_p90_all'],
            planning_time_success_median_s=row['planning_time_s_median_success'],
            clearance_min_mean_success=row['clearance_minimum_mean_success'],
            reverse_mean_success=row['reverse_distance_mean_success'],
            switch_mean_success=row['direction_switch_count_mean_success'],
            energy_proxy_mean_success=row['energy_cost_proxy_mean_success'],
            replanning_mean=row['replanning_count_mean_all'],
            task_success_rate=row['task_success_mean_all'],
        )
        rows.append(row)
    return pd.DataFrame.from_records(rows)


def summarize_long(data: pd.DataFrame,
                   summary: pd.DataFrame | None = None) -> pd.DataFrame:
    """Tidy alternative: one row per group, metric and scope for easy analysis.

    Equivalent to metrics columns in ``summarize``; useful for plotting without
    a very wide CSV. Call with precomputed ``summary`` to avoid recomputation.
    """
    if summary is None:
        summary = summarize(data)
    columns = GROUP_KEYS + ['metric', 'scope', 'denominator'] + list(STATS)
    if summary.empty:
        return pd.DataFrame(columns=columns)
    records = []
    for _, wide in summary.iterrows():
        base = {key: wide[key] for key in GROUP_KEYS}
        for metric in PATH_METRICS:
            records.append({**base, 'metric': metric, 'scope': 'success',
                'denominator': int(wide['successes']),
                **{stat: wide[f'{metric}_{stat}_success'] for stat in STATS}})
        for metric in ATTEMPT_METRICS:
            for scope in ('all', 'success'):
                records.append({**base, 'metric': metric, 'scope': scope,
                    'denominator': int(wide['trials'] if scope == 'all' else wide['successes']),
                    **{stat: wide[f'{metric}_{stat}_{scope}'] for stat in STATS}})
    return pd.DataFrame.from_records(records, columns=columns)
