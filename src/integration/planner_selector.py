"""E5 planner selection, Full-map only: policy decision precedes planner outcomes.

The VLM sees only the planning map, objective and a fixed list of allowed planner
names, never precomputed portfolio results, oracle labels, runtimes or metrics.
Offline/scripted outputs are never represented as remote-VLM evidence.
"""
from __future__ import annotations
import hashlib
import json
import math
import re
from pathlib import Path

VALID_PLANNERS = ('dijkstra', 'astar', 'theta_star', 'rrt', 'rrt_star',
                  'informed_rrt_star', 'prm', 'prm_star')
TASKS = ('shortest', 'safest', 'smoothest')


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':'), default=str).encode('utf-8')).hexdigest()


def validate_pool(pool):
    if not isinstance(pool, (list, tuple)) or not 2 <= len(pool) <= 8:
        raise ValueError('Planner pool must include between 2 and 8 planners')
    if len(set(pool)) != len(pool) or any(not isinstance(n, str) or n not in VALID_PLANNERS for n in pool):
        raise ValueError('Unknown or duplicated planner in portfolio')
    return list(pool)


def _check_task(task):
    if task not in TASKS:
        raise ValueError('Task must be shortest, safest or smoothest')


def public_features(scenario):
    """Public full-map input features only; never examine solved paths or oracle.

    Occupancy density from raster bool mask for processed SLAM or MovingAI cell
    obstacles; unknown geometry records lack density and are flagged as such.
    """
    bounds = scenario.environment.bounds
    xy = list(scenario.start.position[:2])
    goal = list(scenario.goal.position[:2])
    width = float(bounds.maximum[0]) - float(bounds.minimum[0])
    height = float(bounds.maximum[1]) - float(bounds.minimum[1])
    if not (width > 0 and height > 0):
        raise ValueError('Invalid map bounds')
    chord = math.hypot(goal[0] - xy[0], goal[1] - xy[1])
    env = scenario.environment
    meta = env.metadata
    density = None
    if meta.get('planning_grid_path'):
        # A full-map experiment is expressly allowed to load its planning grid.
        from src.environments.obstacles import load_binary_grid
        grid = load_binary_grid(str(meta['planning_grid_path']))
        density = 1.0 - float(grid.mean())
    elif meta.get('source') == 'movingai' and meta.get('width') and meta.get('height'):
        density = min(1.0, len(env.obstacles) / float(meta['width'] * meta['height']))
    return {'start_xy': xy, 'goal_xy': goal, 'width': width, 'height': height,
            'straight_line_distance': chord, 'distance_fraction': chord / math.hypot(width, height),
            'obstacle_density': density, 'density_available': density is not None}


def rule_based_choice(features, pool):
    """Predeclared public-feature heuristic, without portfolio solve outcomes."""
    validate_pool(pool)
    density = features.get('obstacle_density')
    frac = float(features['distance_fraction'])
    # For dense maps prefer complete grid heuristics, otherwise any-angle grid.
    if density is not None and density >= 0.28:
        priority = ('astar', 'dijkstra', 'theta_star', 'prm', 'rrt_star')
    elif frac > 0.50:
        priority = ('theta_star', 'astar', 'informed_rrt_star', 'prm_star')
    else:
        priority = ('theta_star', 'astar', 'prm_star', 'rrt_star')
    return next((name for name in priority if name in pool), pool[0])


def parse_selection(text, pool):
    """Fail closed: one exact JSON object, one enumerated planner, no free-form path."""
    validate_pool(pool)
    if not isinstance(text, str) or len(text) > 20000:
        raise ValueError('Missing or oversized VLM text')
    raw = text.strip()
    if raw.startswith('```'):
        match = re.fullmatch(r'```(?:json)?\s*([\s\S]*?)\s*```', raw, flags=re.I)
        if not match:
            raise ValueError('Invalid markdown enclosure')
        raw = match.group(1).strip()
    def unique(pairs):
        out={}
        for key,value in pairs:
            if key in out:
                raise ValueError('Duplicate JSON key')
            out[key]=value
        return out
    parsed = json.loads(raw, object_pairs_hook=unique)
    if not isinstance(parsed, dict) or set(parsed) - {'selected_planner', 'reason'}:
        raise ValueError('Wrong response schema')
    selected = parsed.get('selected_planner')
    if not isinstance(selected, str) or selected not in pool:
        raise ValueError('Planner must match an enumerated candidate')
    reason = parsed.get('reason','')
    if not isinstance(reason,str) or len(reason)>400:
        raise ValueError('Invalid reason length/type')
    return {'selected_planner':selected, 'reason':reason}


def render_prompts(prompts_yaml, prompt_id, pool, task, features):
    """Prompt template from dedicated E5 YAML (never scattered in notebooks)."""
    import yaml
    _check_task(task); validate_pool(pool)
    data = yaml.safe_load(Path(prompts_yaml).read_text(encoding='utf-8')) or {}
    prompt = (data.get('prompts') or {}).get(prompt_id)
    if not isinstance(prompt,dict) or not isinstance(prompt.get('system'),str) or not isinstance(prompt.get('template'),str):
        raise ValueError(f'Unknown E5 prompt ID: {prompt_id}')
    objective = {'shortest':'Prefer a valid short path for a static point robot.',
                 'safest':'Prefer a successful plan with high minimum obstacle clearance.',
                 'smoothest':'Prefer a successful plan with fewer/lower total heading turns.'}[task]
    values = {'task':task, 'objective':objective,
              'planners_json':json.dumps(pool,ensure_ascii=False),
              'features_json':json.dumps(features,sort_keys=True,ensure_ascii=False)}
    system = prompt['system']
    # Explicit template replacement (safe even if templates contain JSON braces).
    user = prompt['template']
    for key,value in values.items():
        user = user.replace('{'+key+'}',value)
    if '{planners_json}' in user or '{task}' in user:
        raise ValueError('Prompt template contains unresolved fields')
    return system, user, canonical_hash({'system':system,'user':user})


def select_planner(scenario, *, pool, task, mode, prompt_file=None, prompt_id='planner_selection_direct_v1',
                   client=None, alias=None, artifact_dir=None, scripted_choice=None):
    """Policy decision only. The portfolio is NOT solved in this function.

    mode off: deterministic rule; scripted: local fake, remote: actual vision API.
    Returns audit record with selected planner/fallback/response counts.
    """
    _check_task(task); pool=validate_pool(pool)
    if mode not in ('off','scripted','remote'):
        raise ValueError('Mode must be off/scripted/remote')
    features=public_features(scenario)
    rule = rule_based_choice(features,pool)
    out={'selected_planner':rule, 'rule_choice':rule, 'mode':mode,
         'used_actual_vlm':False, 'provider_responses':0, 'accepted_guidance':0,
         'logical_calls':0, 'fallback_used':True, 'public_features':features,
         'prompt_id':prompt_id if mode!='off' else None, 'prompt_sha256':None,
         'response_status':'not_requested' if mode=='off' else 'pending',
         'vlm':{}, 'error_class':None}
    if mode=='off':return out
    if mode=='scripted':
        selected=scripted_choice or pool[-1]
        if selected not in pool:raise ValueError('scripted_choice outside portfolio')
        out.update({'selected_planner':selected,'accepted_guidance':1,'fallback_used':False,
                    'response_status':'scripted_not_real','prompt_id':None})
        return out
    if client is None or not alias or not prompt_file:
        raise ValueError('Remote mode requires a real client, alias and prompt file')
    from src.rendering.vlm_renderer import render_planning_map
    from src.integration.common import request_vlm
    system,user,prompt_sha=render_prompts(prompt_file,prompt_id,pool,task,features)
    out['prompt_sha256']=prompt_sha
    image=render_planning_map(scenario,size_px=768)
    art=Path(artifact_dir) if artifact_dir is not None else None
    # Emit a pre-send record so API errors remain attributable to one prompt.
    if art is not None:
        art.mkdir(parents=True,exist_ok=True)
        (art/'selector_request.json').write_text(json.dumps({
            'prompt_id':prompt_id,'prompt_sha256':prompt_sha,'allowed_planners':pool,
            'task':task,'features':features},indent=2,ensure_ascii=False),encoding='utf-8')
    out['logical_calls']=1
    try:
        response,vlm_stats=request_vlm(client,alias,image,system,user,max_tokens=192,
                                      image_artifact_path=art/'vlm_input.png' if art else None)
        out['provider_responses']=1
        out['vlm']={**vlm_stats, 'response_status':'received'}
        if art is not None:
            (art/'vlm_response.txt').write_text(response.text,encoding='utf-8')
        decision=parse_selection(response.text,pool)
        out.update({'selected_planner':decision['selected_planner'],
                    'accepted_guidance':1,'fallback_used':False,
                    'used_actual_vlm':True,'response_status':'accepted',
                    'reason':decision['reason']})
    except Exception as exc:
        out['error_class']=type(exc).__name__
        # Don't leak provider exception strings: they may contain request credentials.
        out['response_status']='response_rejected' if out['provider_responses'] else 'api_error'
        out['vlm'].update({'error_class':type(exc).__name__,
                           'http_status':getattr(exc,'status_code',None),
                           'http_attempts':getattr(exc,'attempts',None)})
    return out
