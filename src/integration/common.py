"""Validation and reproducible shared scoring for every integration strategy.

Each VLM proposal is untrusted. Only the original 2D planning map and independent
Metrics v2 validator determine whether any proposed route is feasible.
"""
from __future__ import annotations
import copy
import hashlib
import json
import math
import os
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any
from src.datasets.schema import Pose
from src.planners.base import CollisionWorld, PlanResult, dist, motion_profile, path_metrics
from src.evaluation.validity import validate_path
from src.vlm.schemas import VLMRequest
from src.rendering.vlm_renderer import image_to_png

@dataclass
class StrategyResult:
    strategy: str
    success: bool
    path: list = field(default_factory=list)
    metrics: dict = field(default_factory=dict)
    stats: dict = field(default_factory=dict)
    selected: int | None = None
    baseline: dict = field(default_factory=dict)
    vlm: dict = field(default_factory=dict)
    message: str = ''
    artifacts: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


def stable_seed(seed: int, *identifiers: object) -> int:
    payload = json.dumps([seed, *identifiers], ensure_ascii=False, sort_keys=True, default=str)
    return int.from_bytes(hashlib.blake2b(payload.encode(), digest_size=8).digest(), 'big') % (2**31)


def point_robot(scenario):
    """Clone scenario, force the controlled first-stage point robot/full_map profile."""
    s=copy.copy(scenario)
    s.robot=copy.deepcopy(scenario.robot)
    s.robot.type='point'; s.robot.radius=0.; s.robot.width=0.; s.robot.length=0.
    s.robot.allow_forward=True; s.robot.allow_reverse=False
    s.robot.perception_mode='full_map'
    return s


def segment_scenario(scenario, a, b):
    s=copy.copy(scenario)
    s.start=Pose([float(a[0]),float(a[1])])
    s.goal=Pose([float(b[0]),float(b[1])])
    return s


def verify_and_measure(scenario, path, *, planner_name='integrated', collision_step=.1):
    """Independent final-path check (not merely accepting subpath success flags)."""
    if not path or len(path)<2:
        raise ValueError('empty_path')
    path=[(float(p[0]),float(p[1])) for p in path]
    a=tuple(map(float,scenario.start.position)); b=tuple(map(float,scenario.goal.position))
    if dist(a,path[0])>1e-6 or dist(b,path[-1])>1e-6:
        raise ValueError('wrong_global_endpoints')
    ok, reason=validate_path(path,scenario,sample_step=collision_step)
    if not ok:
        raise ValueError(f'final_path_invalid:{reason}')
    world=CollisionWorld(scenario,sample_step=collision_step)
    metrics=path_metrics(path,world)
    traj, robot_metrics=motion_profile(path,scenario)
    metrics['robot_aware']=robot_metrics
    metrics['path_validity']=True
    return path, metrics, traj


def request_vlm(vlm, alias: str, image, system: str, user: str, *, max_tokens=320, image_artifact_path=None):
    """One logical request; HTTP retries remain tracked in the backend response."""
    data=image_to_png(image, max_side=1280)
    # Save the EXACT pixel input sent over the wire (not a re-rendered copy).
    # No secrets, access tokens, or HTTP headers are included in this artifact.
    if image_artifact_path is not None:
        from pathlib import Path
        destination=Path(image_artifact_path)
        destination.parent.mkdir(parents=True,exist_ok=True)
        destination.write_bytes(data)
        (destination.parent/'vlm_prompt.json').write_text(
            json.dumps({'system_prompt':system,'user_prompt':user},ensure_ascii=False,indent=2),
            encoding='utf8')
    req=VLMRequest(model_alias=alias,system_prompt=system,user_prompt=user,
                   image_png=data, temperature=0.0,max_output_tokens=max_tokens)
    start=time.perf_counter()
    result=vlm.generate(req)
    elapsed=time.perf_counter()-start
    return result, {'image_sha256':hashlib.sha256(data).hexdigest(), 'image_path':str(image_artifact_path) if image_artifact_path else None, 'model_alias':alias, 'provider':result.provider,'model_id':result.model_id,
        'calls':1,'response_received':True,'latency_s':elapsed,'provider_latency_s':result.latency_s,
        'http_attempts':getattr(result,'attempts',None),'input_tokens':result.input_tokens,
        'output_tokens':result.output_tokens,'total_tokens':result.total_tokens}


def scalar_metrics(metrics: dict) -> dict:
    if not metrics: return {}
    return {'length':metrics.get('length'),
        'clearance_minimum':metrics.get('clearance',{}).get('minimum'),
        'clearance_average':metrics.get('clearance',{}).get('average'),
        'turning_total_turn_rad':metrics.get('turning',{}).get('total_turn'),
        'turn_squared_cost_rad2':metrics.get('smoothness',{}).get('turn_squared_cost_rad2'),
        'energy_cost_proxy':metrics.get('robot_aware',{}).get('energy_cost_proxy'),
        'execution_time_s':metrics.get('robot_aware',{}).get('execution_time_s')}


def planner_metrics(result: PlanResult):
    return scalar_metrics(result.metrics) if result.success else {}


def _safe_diagnostic(value):
    if value is None: return None
    text=str(value)
    for key,secret in os.environ.items():
        if secret and len(secret)>=8 and any(k in key.upper() for k in ('API_KEY','TOKEN','AUTHORIZATION')):
            text=text.replace(secret,'[REDACTED]')
    text=re.sub(r'(?i)bearer\s+\S+', 'Bearer [REDACTED]', text)
    text=re.sub(r'(?i)(api[_ -]?key|token|authorization)\s*[:=]\s*\S+', r'\1=[REDACTED]', text)
    return text[:180]


def exception_meta(exc: Exception) -> dict:
    """Sanitized error metadata; never include raw HTTP payload or headers."""
    return {'error_class':type(exc).__name__,
        'error_reason':_safe_diagnostic(getattr(exc,'reason',None) or str(exc)),
        'provider_message':_safe_diagnostic(getattr(exc,'provider_message',None)),
        'http_status':getattr(exc,'status_code',None),
        'provider_error_code':getattr(exc,'provider_code',None),
        'http_attempts':getattr(exc,'attempts',None)}


def merge_failure(metadata, exc, stage):
    failure = exception_meta(exc)
    metadata.update({k:v for k,v in failure.items() if v is not None})
    metadata['failure_stage'] = stage
    return metadata


def response_accounting(response):
    return {'http_attempts':getattr(response,'attempts',None),
            'input_tokens':getattr(response,'input_tokens',None),
            'output_tokens':getattr(response,'output_tokens',None),
            'total_tokens':getattr(response,'total_tokens',None)}


def summarize_navigation_calls(events, key):
    rows=[e[key] for e in events if e.get(key,{}).get('requested')]
    result={'logical_calls':len(rows),'responses':sum(bool(r.get('response_received')) for r in rows)}
    for k in ('http_attempts','input_tokens','output_tokens','total_tokens'):
        vals=[r.get(k) for r in rows]
        result[k]=sum(vals) if all(type(v) is int and v>=0 for v in vals) else None
        result[k+'_known_sum']=sum(v for v in vals if type(v) is int and v>=0)
        result[k+'_known_count']=sum(type(v) is int and v>=0 for v in vals)
    return result


def classify_vlm_failure(metadata: dict, message: str) -> str:
    """Separate remote faults, parser errors and geometric proposal rejection."""
    if metadata.get('failure_stage') == 'planner':
        return 'planner_exception'
    if metadata.get('failure_stage') == 'proposal':
        return 'invalid_proposal'
    status=metadata.get('http_status')
    if (metadata.get('failure_stage') == 'request' or metadata.get('error_class') == 'VLMAPIError'
            or (type(status) is int and status >= 400)):
        return 'api_error'
    if message == 'vlm_request_failed':
        return 'api_error'
    if metadata.get('error_class') and message == 'invalid_vlm_proposal':
        return 'invalid_proposal'
    if 'invalid' in message or 'proposal' in message:
        return 'invalid_proposal'
    return 'failure'
