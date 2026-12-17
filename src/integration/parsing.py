"""Strict geometric proposal parsers. Never execute VLM-generated code."""
from __future__ import annotations
import json
import math
import re


def _json_object(response: str):
    content=str(response or '').strip()
    match=re.fullmatch(r'```(?:json)?\s*(\{.*\})\s*```',content,flags=re.I|re.S)
    if match: content=match.group(1)
    obj=json.loads(content)
    if not isinstance(obj,dict): raise ValueError('expected_json_object')
    return obj


def normalized_points(response: str, *, key='waypoints', max_points=3):
    obj=_json_object(response)
    points=obj.get(key)
    if not isinstance(points,list) or len(points)>max_points:
        raise ValueError(f'expected_{key}_list_max_{max_points}')
    result=[]
    for p in points:
        if not isinstance(p,(tuple,list)) or len(p)!=2:
            raise ValueError('waypoint_must_be_2d_pair')
        if any(type(x) not in (float,int) or not math.isfinite(x) or x<0 or x>1 for x in p):
            raise ValueError('waypoint_coordinates_must_be_finite_in_0_1')
        result.append((float(p[0]),float(p[1])))
    return result


def parse_sampling(response: str):
    obj=_json_object(response)
    center=obj.get('region_center')
    if not isinstance(center,list) or len(center)!=2:
        raise ValueError('region_center_missing')
    if any(type(x) not in (float,int) or not math.isfinite(x) or x<0 or x>1 for x in center):
        raise ValueError('region_center_invalid')
    radius=obj.get('region_radius',0.12)
    if type(radius) not in (int,float) or not math.isfinite(radius) or not 0.02<=radius<=0.40:
        raise ValueError('region_radius_out_of_range')
    return (tuple(map(float,center)),float(radius))


def normalized_to_map(scenario, p):
    lo=scenario.environment.bounds.minimum; hi=scenario.environment.bounds.maximum
    return (lo[0]+p[0]*(hi[0]-lo[0]),lo[1]+p[1]*(hi[1]-lo[1]))
