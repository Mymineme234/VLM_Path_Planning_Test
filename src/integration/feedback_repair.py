"""P4.3 / E7: belief-only feedback & bounded repair, no changes to P3/E6.

Simulator exclusively owns TrueWorldGrid, observe() and private interlock.
VLM sees public BeliefSnapshot rendering, current task, recent public history,
and a STRICTLY ENUMERATED set of repair actions. It cannot supply arbitrary
coordinates or authorize stepping into UNKNOWN or OCCUPIED cells.

This is a static point-robot offline/remote *engineering pilot*. E7 paired
benchmark and larger map pools belong to P4.4, not this P4.3 core.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
import time
from typing import Any

from src.environments.observation_raycast import UNKNOWN, TrueWorldGrid, SensorSpec, observe
from src.environments.belief_map import BeliefMap, BeliefSnapshot
from src.environments.frontier import rank_frontiers
from src.environments.online_navigation import (
    NavigationResult, NavigationSpec, _cell_center, _cell_from_world,
    _direction_to_unknown, _yaw_to_cell, plan_belief_path,
)
from src.integration.frontier_guidance import render_public_belief_png

SYSTEM_PROMPT = (
    'You assist a classical robot navigator after an explicit navigation feedback event. '
    'Gray cells are UNKNOWN, not verified free or obstacles. '
    'Choose ONLY one of the supplied candidate frontier IDs, or one supplied scan direction. '
    'Do not invent coordinates, obstacles or paths. No unsafe movement is permitted. '
    'Output STRICT JSON only, exactly one of: '
    '{"action":"select_frontier","candidate_id":integer} or '
    '{"action":"rotate_scan","direction":"north|east|south|west"}. '
    'A separate deterministic planner and simulator validate and execute actions.'
)
CARDINAL = {'north': (0, -1), 'east': (1, 0),
            'south': (0, 1), 'west': (-1, 0)}


@dataclass(frozen=True)
class E7Spec:
    model_alias: str = 'scripted_test_only'
    max_repair_calls: int = 2
    revisit_threshold: int = 2
    history_window: int = 12
    cooldown_scans: int = 3
    max_candidates: int = 12
    fallback_policy: str = 'information_gain'
    max_output_tokens: int = 128

    def __post_init__(self) -> None:
        if not isinstance(self.model_alias, str) or not self.model_alias.strip():
            raise ValueError('model_alias must be nonempty')
        for name in ('max_repair_calls', 'revisit_threshold', 'history_window',
                     'cooldown_scans', 'max_candidates', 'max_output_tokens'):
            value = getattr(self, name)
            if type(value) is not int or value < (0 if name == 'max_repair_calls' else 1):
                raise ValueError(f'Invalid {name}')
        if self.revisit_threshold < 2:
            raise ValueError('revisit_threshold >= 2')
        if self.history_window < self.revisit_threshold:
            raise ValueError('history_window must be >= revisit_threshold')
        if self.fallback_policy not in ('nearest', 'information_gain'):
            raise ValueError('Invalid fallback_policy')


def feedback_reason(history_cells: tuple[tuple[int, int], ...],
                    new_information: int, frontier_available: bool,
                    preferred_is_current: bool, spec: E7Spec) -> str | None:
    """Public-only trigger. No hidden obstacle or ground-truth test."""
    if not history_cells or type(new_information) is not int or new_information < 0:
        raise ValueError('Invalid feedback history')
    if not frontier_available:
        return 'no_reachable_frontier'
    if preferred_is_current and new_information == 0:
        return 'stagnant_frontier'
    if Counter(history_cells[-spec.history_window:])[history_cells[-1]] >= spec.revisit_threshold:
        return 'revisited_cell'
    return None


def _scan_directions(belief: BeliefSnapshot, current: tuple[int, int]) -> tuple[str, ...]:
    if not isinstance(belief, BeliefSnapshot):
        raise TypeError('Only belief is accepted')
    x, y = current
    h, w = belief.shape
    if not belief.can_execute_cell(x, y):
        raise ValueError('Current cell must be known FREE')
    return tuple(name for name, (dx, dy) in CARDINAL.items()
                 if 0 <= x+dx < w and 0 <= y+dy < h
                 and int(belief.cells[y+dy, x+dx]) == UNKNOWN)


def build_feedback_context(belief: BeliefSnapshot,
                           pose: tuple[float, float], goal: tuple[float, float],
                           history_cells: tuple[tuple[int, int], ...],
                           reason: str, spec: E7Spec,
                           gain_radius_cells: float = 4.0,
                           new_information: int = 0) -> tuple[dict, tuple, tuple[str,...]]:
    """Build strict public E7 context with listed and reachable repair choices."""
    if not isinstance(belief, BeliefSnapshot):
        raise TypeError('E7 accepts a BeliefSnapshot, never TrueWorldGrid')
    if reason not in ('no_reachable_frontier', 'stagnant_frontier', 'revisited_cell'):
        raise ValueError('Unsupported feedback reason')
    if not history_cells:
        raise ValueError('Empty public navigation history')
    current = _cell_from_world(belief.origin, pose)
    if history_cells[-1] != current or not belief.can_execute_cell(*current):
        raise ValueError('Public history/pose inconsistent with known FREE')
    if type(new_information) is not int or new_information < 0:
        raise ValueError('new_information must be nonnegative')
    nearest = rank_frontiers(belief, 'nearest', pose_xy=pose,
                             gain_radius_cells=gain_radius_cells)
    candidates = tuple(c for c in nearest.candidates if c.reachable
                       and c.target_cell_xy != current)[:spec.max_candidates]
    directions = _scan_directions(belief, current)
    counts = belief.counts()
    ctx = {'schema': 'e7_feedback_repair_v1',
           'reason': reason,
           'position_cell_xy': list(current),
           'goal_world_xy': list(goal),
           'recent_visited_cells_xy': [list(cell) for cell in history_cells[-spec.history_window:]],
           'newly_observed_cells': new_information,
           'belief_shape_yx': list(belief.shape),
           'known_free': counts['free'], 'known_occupied': counts['occupied'],
           'unknown': counts['unknown'],
           'candidates': [dict(candidate_id=c.region_id,
                               target_cell_xy=list(c.target_cell_xy),
                               distance_known_free_steps=c.geodesic_steps,
                               unknown_gain_proxy=c.unknown_gain_cells) for c in candidates],
           'allowed_scan_directions': list(directions),
           'instruction': 'Select one explicitly allowed action. Do not assume UNKNOWN is traversable.'}
    return ctx, candidates, directions


def parse_repair(text: str, valid_ids: set[int], valid_directions: tuple[str,...]) -> dict:
    """No permissive parser or free-form coordinates: strict validated actions."""
    if not isinstance(text, str) or len(text) > 20000:
        raise ValueError('invalid_response_text')
    raw = text.strip()
    if raw.startswith('```'):
        lines = raw.splitlines()
        if len(lines) < 3 or not lines[-1].strip().startswith('```'):
            raise ValueError('invalid_code_fence')
        raw = '\n'.join(lines[1:-1]).strip()
    try:
        obj = json.loads(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError('invalid_json') from exc
    if not isinstance(obj, dict) or type(obj.get('action')) is not str:
        raise ValueError('invalid_schema')
    if obj['action'] == 'select_frontier':
        if set(obj) != {'action', 'candidate_id'} or type(obj['candidate_id']) is not int:
            raise ValueError('invalid_frontier_schema')
        if obj['candidate_id'] not in valid_ids:
            raise ValueError('invalid_candidate_id')
        return {'action': 'select_frontier', 'candidate_id': obj['candidate_id']}
    if obj['action'] == 'rotate_scan':
        if set(obj) != {'action', 'direction'} or type(obj['direction']) is not str:
            raise ValueError('invalid_rotation_schema')
        if obj['direction'] not in valid_directions:
            raise ValueError('invalid_scan_direction')
        return {'action': 'rotate_scan', 'direction': obj['direction']}
    raise ValueError('unsupported_action')


def _deterministic_repair(belief: BeliefSnapshot, position: tuple[float,float],
                          current: tuple[int,int], spec: E7Spec,
                          gain_radius_cells: float, new_information: int,
                          valid_directions: tuple[str,...]) -> dict | None:
    ranking = rank_frontiers(belief, spec.fallback_policy,
                             pose_xy=position, gain_radius_cells=gain_radius_cells)
    candidate = next((c for c in ranking.candidates if c.reachable
                      and c.target_cell_xy != current), None)
    if candidate is not None:
        return {'action': 'select_frontier', 'candidate_id': candidate.region_id,
                'target_cell_xy': list(candidate.target_cell_xy)}
    if valid_directions:
        return {'action': 'rotate_scan', 'direction': valid_directions[0]}
    return None


from .common import response_accounting, merge_failure, summarize_navigation_calls


def choose_repair(belief: BeliefSnapshot, position: tuple[float,float],
                  goal: tuple[float,float], history_cells: tuple[tuple[int,int],...],
                  reason: str, spec: E7Spec, client: Any = None,
                  *, calls_so_far: int = 0, gain_radius_cells: float = 4.0,
                  new_information: int = 0, artifact_sink=None) -> tuple[dict | None, dict]:
    """Choose only a known-FREE frontier or a scan to adjacent UNKNOWN.

    Invalid/failed provider output falls back to deterministic repair, never
    treats a provider call as evidence of accepted VLM guidance.
    """
    context, candidates, directions = build_feedback_context(
        belief, position, goal, history_cells, reason, spec,
        gain_radius_cells=gain_radius_cells, new_information=new_information)
    current = history_cells[-1]
    fallback = _deterministic_repair(belief, position, current, spec,
                                     gain_radius_cells, new_information, directions)
    info = {'reason': reason, 'mode': 'deterministic_fallback',
            'requested': False, 'response_received': False, 'parsed': False, 'geometry_valid': False, 'accepted': False,
            'applied': False, 'latency_s': 0.0, 'error_class': None,
            'available_candidates': len(candidates), 'available_rotations': len(directions)}
    if client is None or calls_so_far >= spec.max_repair_calls or not (candidates or directions):
        info['error_class'] = 'no_client_or_budget_or_options'
        return fallback, info
    info['requested'] = True
    tic = time.perf_counter()
    try:
        from src.vlm.schemas import VLMRequest
        img = render_public_belief_png(belief, position, goal, candidates)
        prompt = {'system': SYSTEM_PROMPT, 'user': context}
        if artifact_sink is not None:
            artifact_sink('image', calls_so_far + 1, img)
            artifact_sink('prompt', calls_so_far + 1, prompt)
        req = VLMRequest(model_alias=spec.model_alias,
                         system_prompt=SYSTEM_PROMPT,
                         user_prompt=json.dumps(context, sort_keys=True, ensure_ascii=False),
                         image_png=img, temperature=0.0,
                         max_output_tokens=spec.max_output_tokens)
        response = client.generate(req)
        info.update(response_received=True, **response_accounting(response))
        if not isinstance(response.text, str):
            raise ValueError('missing_response_text')
        if artifact_sink is not None:
            artifact_sink('response', calls_so_far + 1, response.text)
        info['response_received'] = True
        info['provider'] = getattr(response, 'provider', None)
        info['model_id'] = getattr(response, 'model_id', None)
        info['image_sha256'] = hashlib.sha256(img).hexdigest()
        choice = parse_repair(response.text, {c.region_id for c in candidates}, directions)
        info['parsed'] = True
        if choice['action'] == 'select_frontier':
            found = next(c for c in candidates if c.region_id == choice['candidate_id'])
            if not belief.can_execute_cell(*found.target_cell_xy):
                raise ValueError('frontier_not_known_free')
            if plan_belief_path(belief, current, found.target_cell_xy, 'conservative') is None:
                raise ValueError('frontier_unreachable')
            choice = dict(choice, target_cell_xy=list(found.target_cell_xy))
        info['geometry_valid'] = True
        info['accepted'] = True
        info['mode'] = 'vlm_accepted'
        return choice, info
    except Exception as exc:
        # Log only safe structured metadata, never request bodies or credentials.
        merge_failure(info,exc,'proposal' if info['response_received'] else 'request')
        info['error_reason']=getattr(exc,'reason',None) if type(exc).__name__=='VLMAPIError' else None
        info['error_class'] = type(exc).__name__
        reason = getattr(exc, 'reason', None)
        allowed = {
            'missing_api_key', 'http_error', 'retryable_http_error',
            'network_error', 'malformed_api_response', 'unknown_api_error'
        }
        info['error_reason'] = reason if reason in allowed else None
        status = getattr(exc, 'status_code', None)
        info['http_status'] = status if type(status) is int else None
        attempts = getattr(exc, 'attempts', None)
        info['api_attempts'] = attempts if type(attempts) is int else None
        return fallback, info
    finally:
        info['latency_s'] = round(time.perf_counter()-tic, 6)


def _turn_to(direction: str) -> float:
    dx, dy = CARDINAL[direction]
    return math.atan2(dy, dx)


def simulate_feedback_navigation(world: TrueWorldGrid, *,
                                 start_xy: tuple[float,float],
                                 goal_xy: tuple[float,float],
                                 sensor: SensorSpec,
                                 nav_spec: NavigationSpec,
                                 e7_spec: E7Spec,
                                 client: Any = None,
                                 artifact_sink=None) -> dict:
    """Independent E7 simulator, preserving P3/E6 code and replay auditing.

    Feedback occurs only on explicit public triggers; a valid repair action
    must pass the unchanged known-FREE executor + private simulator interlock.
    """
    if not isinstance(world, TrueWorldGrid) or not isinstance(sensor, SensorSpec):
        raise TypeError('Expected private world and sensor')
    if not isinstance(nav_spec, NavigationSpec) or not isinstance(e7_spec, E7Spec):
        raise TypeError('Invalid navigation/repair spec')
    if nav_spec.unknown_policy != 'conservative':
        raise ValueError('P4.3 E7 core supports conservative execution only')
    start = _cell_from_world(world.origin, start_xy)
    goal = _cell_from_world(world.origin, goal_xy)
    if not world.in_bounds(*start) or not world.free_at(*start) or not world.in_bounds(*goal):
        raise ValueError('Invalid simulator start/goal bounds')
    pos = _cell_center(world.origin, start)
    destination = _cell_center(world.origin, goal)
    belief = BeliefMap(world.shape, origin=world.origin, conflict_policy='reject')
    yaw = math.radians(nav_spec.initial_yaw_deg)
    track = [pos]
    visits = [start]
    history = []
    scans = moves = rotations = replans = frontier_selections = 0
    triggers = calls = responses = accepted = applied = fallback_events = 0
    repair_latency = 0.0
    last_feedback_scan = -e7_spec.cooldown_scans
    status, success = 'scan_budget_exhausted', False
    stagnant = 0
    for _ in range(nav_spec.max_scans):
        frame = observe(world, x=pos[0], y=pos[1], yaw_rad=yaw, sensor=sensor)
        info = belief.fuse(frame)
        snap = belief.snapshot()
        scans += 1
        current = _cell_from_world(snap.origin, pos)
        newly = info.newly_free + info.newly_occupied
        log = {'scan': scans, 'pose_xy': list(pos),
               'yaw_deg': round(math.degrees(yaw)%360, 8),
               'newly_known': newly, 'unknown': info.unknown,
               'known_free': info.known_free, 'known_occupied': info.known_occupied}
        if current == goal:
            success, status = True, 'reached_goal'
            log['action'] = 'arrived'
            history.append(log)
            break
        if replans >= nav_spec.max_replans:
            status = 'replan_budget_exhausted'
            log.update(action='stop', reason=status)
            history.append(log)
            break
        replans += 1
        route = plan_belief_path(snap, current, goal, 'conservative')
        target = goal
        decision = 'goal'
        repair_choice = None
        repair_info = None
        if route is None:
            frontier_selections += 1
            nearest = rank_frontiers(snap, 'nearest', pose_xy=pos,
                                     gain_radius_cells=nav_spec.gain_radius_cells)
            candidates = tuple(c for c in nearest.candidates if c.reachable)
            preferred = candidates[0] if candidates else None
            reason = feedback_reason(tuple(visits), newly, bool(candidates),
                                     bool(preferred and preferred.target_cell_xy == current),
                                     e7_spec)
            if reason is not None and scans-last_feedback_scan >= e7_spec.cooldown_scans:
                triggers += 1
                last_feedback_scan = scans
                repair_choice, repair_info = choose_repair(
                    snap, pos, destination, tuple(visits), reason, e7_spec, client,
                    calls_so_far=calls, gain_radius_cells=nav_spec.gain_radius_cells,
                    new_information=newly, artifact_sink=artifact_sink)
                if repair_info['requested']: calls += 1
                if repair_info['response_received']: responses += 1
                if repair_info['accepted']: accepted += 1
                repair_latency += repair_info['latency_s']
                log['repair_feedback'] = repair_info
            if repair_choice is not None:
                if repair_choice['action'] == 'rotate_scan':
                    # Direction has already been validated against adjacent UNKNOWN.
                    yaw = _turn_to(repair_choice['direction'])
                    rotations += 1
                    log.update(action='rotate_scan_next', decision='repair_rotation',
                               next_yaw_deg=round(math.degrees(yaw)%360,8),
                               repair_action=repair_choice['action'])
                    if repair_info is not None:
                        repair_info['applied'] = True
                        applied += 1 if repair_info['accepted'] else 0
                        fallback_events += 0 if repair_info['accepted'] else 1
                    history.append(log)
                    stagnant = stagnant+1 if newly==0 else 0
                    if stagnant >= nav_spec.max_stagnant_scans:
                        status = 'stalled_no_new_information'
                        break
                    continue
                target = tuple(repair_choice['target_cell_xy'])
                route = plan_belief_path(snap, current, target, 'conservative')
                decision = 'repair_frontier'
                if route is None:
                    # Even the internal repair is not trusted to bypass routing.
                    status = 'repair_routing_failed'
                    log.update(action='stop', reason=status)
                    history.append(log)
                    break
                if repair_info is not None:
                    repair_info['applied'] = True
                    applied += 1 if repair_info['accepted'] else 0
                    fallback_events += 0 if repair_info['accepted'] else 1
            else:
                if repair_info is not None: fallback_events += 1
                if not candidates:
                    status = 'no_reachable_frontier'
                    log.update(action='stop', reason=status)
                    history.append(log)
                    break
                preferred = candidates[0]
                if preferred.target_cell_xy == current and newly == 0:
                    alternative = next((c for c in candidates if c.target_cell_xy != current), None)
                    if alternative is not None: preferred = alternative
                target = preferred.target_cell_xy
                route = plan_belief_path(snap, current, target, 'conservative')
                decision = 'frontier'
                if route is None:
                    status = 'frontier_routing_failed'
                    log.update(action='stop', reason=status)
                    history.append(log)
                    break
        log.update(decision=decision, target_cell_xy=list(target), route_cells=len(route))
        if len(route)>1 and snap.can_execute_cell(*route[1]):
            if moves >= nav_spec.max_moves:
                status = 'move_budget_exhausted'
                log.update(action='stop', reason=status)
                history.append(log)
                break
            nxt_cell = route[1]
            nxt = _cell_center(snap.origin, nxt_cell)
            if (abs(current[0]-nxt_cell[0])+abs(current[1]-nxt_cell[1]) != 1
                    or not snap.can_execute_segment(pos, nxt)):
                status = 'belief_execution_rejected'
                log.update(action='stop', reason=status)
                history.append(log)
                break
            if not world.free_at(*nxt_cell):
                status = 'simulator_safety_interlock'
                log.update(action='stop', reason=status)
                history.append(log)
                break
            yaw = _yaw_to_cell(current, nxt_cell)
            pos = nxt
            track.append(pos)
            visits.append(nxt_cell)
            moves += 1
            stagnant = 0
            log.update(action='move', next_xy=list(pos))
            history.append(log)
            continue
        # No safe movement: seek unobserved cells using only public belief.
        angle = _direction_to_unknown(snap, current, goal)
        if angle is None:
            status = 'stalled_no_observable_frontier'
            log.update(action='stop', reason=status)
            history.append(log)
            break
        yaw = angle
        rotations += 1
        stagnant = stagnant + 1 if newly == 0 else 0
        log.update(action='rotate_scan_next', next_yaw_deg=round(math.degrees(yaw)%360,8))
        history.append(log)
        if stagnant >= nav_spec.max_stagnant_scans:
            status = 'stalled_no_new_information'
            break
    result = NavigationResult(success, status, track[0], destination, pos,
                              tuple(track), scans, moves, rotations, replans,
                              frontier_selections, float(moves), belief.snapshot(),
                              tuple(history), nav_spec.frontier_policy,
                              nav_spec.unknown_policy, sensor)
    from src.environments.paired_validation import audit_navigation
    audit = audit_navigation(world, result)
    return {'phase': 'Phase4_E7', 'mode': 'feedback_repair_core_pilot',
            'success': success, 'status': status,
            'start_xy': list(track[0]), 'goal_xy': list(destination),
            'final_xy': list(pos), 'travel_distance': float(moves),
            'scans': scans, 'moves': moves, 'rotations': rotations,
            'replans': replans, 'frontier_selections': frontier_selections,
            'feedback_triggers': triggers, 'repair_calls': calls,
            'provider_responses': responses, 'accepted_repairs': accepted,
            'communication':summarize_navigation_calls(history,'repair_feedback'),
            'applied_valid_repairs': applied,
            'applied_real_vlm_repairs': (applied if client is not None and getattr(client, 'is_remote_provider', False) else 0),
            'fallback_repair_events': fallback_events,
            'repair_latency_s': round(repair_latency,6),
            'used_actual_vlm': bool(applied and client is not None
                                    and getattr(client, 'is_remote_provider', False)),
            'final_belief_counts': belief.snapshot().counts(),
            'audit': audit, 'steps': list(history),
            'executed_path_xy': [list(p) for p in track],
            'final_belief': belief.snapshot().to_public_dict(),
            'scope': 'Static point robot; engineering pilot. No truth given to repair policy.'}
