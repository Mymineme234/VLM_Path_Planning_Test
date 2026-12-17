"""P5.5a.3 development-only trajectory audit and map-balanced P5.4 plan builder.

Add-only; no planner changes, no provider calls. All existing scientific
artifacts remain immutable. Reuses P5.4 verification and P5.5a record audits.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path

from src.experiments import p5_main_runner as runner
from src.experiments import p5_development_screening as screening

SCHEMA = 'p5_development_trajectory_audit_v1_0'


def _point(value):
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return None
    if any(type(x) not in (int, float) or not math.isfinite(x) for x in value):
        return None
    return tuple(float(x) for x in value)


def _l1(a, b):
    if a is None or b is None:
        return None
    return round(abs(a[0]-b[0])+abs(a[1]-b[1]), 6)


def path_stats(guided):
    """Explicitly leave trajectory metrics missing when a path was not saved."""
    path = guided.get('executed_path_xy')
    start, goal, final = (_point(guided.get(k)) for k in ('start_xy', 'goal_xy', 'final_xy'))
    initial, ending = _l1(start, goal), _l1(final, goal)
    result = {
        'path_status': 'not_saved', 'unique_positions': None,
        'revisited_moves': None, 'direct_backtracks': None,
        'first_goal_nearest_move': None, 'closest_goal_l1': None,
        'final_goal_l1': ending, 'initial_goal_l1': initial,
        'goal_distance_rebound': None,
        'net_goal_progress_l1': (round(initial-ending, 6) if initial is not None and ending is not None else None),
        'path_length_saved': None,
    }
    if path is None:
        return result
    if not isinstance(path, list) or not path:
        raise ValueError('Saved path must be a non-empty sequence')
    pts = [_point(p) for p in path]
    if any(p is None for p in pts):
        raise ValueError('Saved path includes malformed coordinates')
    if start is not None and pts[0] != start:
        raise ValueError('Saved path start does not match guided start')
    if final is not None and pts[-1] != final:
        raise ValueError('Saved path final does not match guided final')
    moves = guided.get('moves')
    if type(moves) is int and len(pts) != moves + 1:
        raise ValueError('Saved path count disagrees with recorded moves')
    visited = {pts[0]}
    revisits = 0
    backtracks = 0
    for i in range(1, len(pts)):
        if pts[i] in visited:
            revisits += 1
        visited.add(pts[i])
        if i >= 2 and pts[i] == pts[i-2]:
            backtracks += 1
    nearest, first_nearest = None, None
    if goal is not None:
        distances = [_l1(p, goal) for p in pts]
        nearest = min(distances)
        first_nearest = distances.index(nearest)
    result.update({
        'path_status': 'observed', 'unique_positions': len(visited),
        'revisited_moves': revisits, 'direct_backtracks': backtracks,
        'first_goal_nearest_move': first_nearest, 'closest_goal_l1': nearest,
        'goal_distance_rebound': (round(ending-nearest, 6) if ending is not None and nearest is not None else None),
        'path_length_saved': len(pts)
    })
    return result


def _require_offline_completed(repo, plan_dir):
    run = runner.safe(repo, plan_dir)
    if not run.is_dir():
        raise FileNotFoundError(run)
    plan = runner.check_plan(repo, run, check_live=True)
    if plan['config']['mode'] != 'off' or plan['config']['split'] != 'development':
        raise ValueError('This diagnostic requires an offline development P5.4 plan')
    if set(plan['config']['experiments']) - {'E6','E7'}:
        raise ValueError('This trajectory diagnostic supports E6/E7 only')
    state = runner.status(run, plan)
    if state['problem_jobs'] or state['counts'].get('corrupt') or state['counts'].get('uncertain_or_failed') or state['counts'].get('pending'):
        raise ValueError('Require every P5.4 job completed and verified: ' + repr(state))
    return run, plan


def audit_run(repo: Path, plan_dir):
    repo = repo.resolve()
    run, plan = _require_offline_completed(repo, plan_dir)
    # Re-use every metadata/safety/paired-baseline cross-check from P5.5a.
    screened = screening.collect(repo, [run])
    rows = []
    inputs = []
    for item in plan['jobs']:
        if item['identity']['experiment'] not in ('E6','E7'):
            continue
        case, exp = item['case'], item['identity']['experiment']
        folder = run/'jobs'/item['job_id']
        raw = runner.read(folder/'details.json')
        native = raw['details']; guided = native['guided']
        trajectory = path_stats(guided)
        baselines = native.get('baselines', {})
        winning = [name for name, b in baselines.items() if b.get('success') is True and not guided['success']]
        row = {'job_id':item['job_id'],'experiment':exp,
               'case_id':case['case_id'],'dataset':case['dataset'],
               'map_id':case['map_id'],'map_family':case['map_family'],
               'map_sha256':case['map_sha256'],'success':guided['success'],
               'failure_reason':guided.get('status') if not guided['success'] else None,
               'moves':guided.get('moves'),'scans':guided.get('scans'),
               'replans':guided.get('replans'),
               'safety_audit_pass':native['safety_audit'].get('pass'),
               'actual_vlm_used':raw.get('actual_vlm_used'),
               'baseline_success':{name:b.get('success') for name,b in baselines.items()},
               'baseline_only_wins':winning,
               'offline_shortest_steps':case.get('offline_shortest_steps')}
        row.update(trajectory)
        rows.append(row)
        required = [folder/'STARTED.json',folder/'COMPLETED.json',folder/'record.json',folder/'details.json']
        child = folder/'child'
        for optional in (child/'summary.json', child/('e6_trace.json' if exp=='E6' else 'e7_trace.json')):
            if optional.is_file():
                required.append(optional)
        for file in required:
            if not file.is_file():
                raise FileNotFoundError(file)
            inputs.append({'path':runner.rel(repo,file),'sha256':runner.sha(file)})
    inputs.append({'path':runner.rel(repo,run/'plan.json'),'sha256':runner.sha(run/'plan.json')})
    maps = defaultdict(list)
    for row in rows:
        maps[(row['map_family'],row['dataset'],row['map_id'],row['map_sha256'])].append(row)
    coverage = []
    for key, members in sorted(maps.items()):
        coverage.append({'map_family':key[0], 'dataset':key[1], 'map_id':key[2],
              'map_sha256':key[3], 'jobs':len(members),
              'guided_successes':sum(r['success'] is True for r in members),
              'move_budget_exhausted':sum(r['failure_reason']=='move_budget_exhausted' for r in members),
              'saved_paths':sum(r['path_status']=='observed' for r in members)})
    return {'schema':SCHEMA,'scope':'DEVELOPMENT_OFFLINE_NOT_MAIN',
            'source_plan_sha256':plan['plan_sha256'],'source_plan':runner.rel(repo,run),
            'job_count':len(rows),'map_count':len(maps),
            'map_family_count':len({r['map_family'] for r in rows}),
            'rows':rows,'map_coverage':coverage,'inputs':inputs,
            'paired_comparisons':screened['paired_comparisons'],
            'main_ready':False,'api_requests_made':0,
            'limitations':[
                'Development/offline only; VLM was not evaluated.',
                'Map/episode observations are clustered; do not infer significance from episode counts.',
                'No E7 executed path was saved when path_status=not_saved; trajectory metrics remain missing.',
                'details.json was not pinned at P5.4 completion; this audit fingerprints its current bytes only.',
                'Failure trajectory measurements are diagnostics, never successful path-quality scores.',
                'A safe execution replay does not certify scientific independence or zero leakage.'
            ]}


def _csv(data):
    b = io.StringIO(newline='')
    if data:
        fieldnames = list(data[0])
        writer = csv.DictWriter(b,fieldnames=fieldnames)
        writer.writeheader()
        for row in data:
            converted = {k:(json.dumps(v,ensure_ascii=False,sort_keys=True) if isinstance(v,(dict,list)) else v) for k,v in row.items()}
            writer.writerow(converted)
    return b.getvalue().encode('utf-8-sig')


def _report(data):
    lines = ['# P5.5a.3 - Development trajectory diagnosis','',
        '**NOT an independent main benchmark. No VLM API was invoked.**','',
        f"Jobs: {data['job_count']}; distinct maps: {data['map_count']}; map families: {data['map_family_count']}.",
        '', '## Coverage', '',
        '| Family | Map | Jobs | Guided success | Move-budget failures | Saved trajectories |',
        '|---|---|---:|---:|---:|---:|']
    for x in data['map_coverage']:
        lines.append(f"| {x['map_family']} | {x['map_id']} | {x['jobs']} | {x['guided_successes']} | {x['move_budget_exhausted']} | {x['saved_paths']} |")
    lines += ['', '## Trajectory diagnostics', '',
       '| Experiment | Case | Success | Final L1 to goal | Closest L1 to goal | Revisits | Backtracks | Baseline-only wins |',
       '|---|---|---|---:|---:|---:|---:|---|']
    for r in data['rows']:
        def fmt(v):return 'not recorded' if v is None else str(v)
        lines.append(f"| {r['experiment']} | {r['case_id']} | {r['success']} | {fmt(r['final_goal_l1'])} | {fmt(r['closest_goal_l1'])} | {fmt(r['revisited_moves'])} | {fmt(r['direct_backtracks'])} | {', '.join(r['baseline_only_wins']) or 'none'} |")
    lines += ['', '## Interpretation notes','']
    lines += ['- '+t for t in data['limitations']]
    lines += ['', 'Next: an independently versioned, map-balanced **development** plan; compare unchanged E6/E7 baselines before any Gemini calls.', '']
    return '\n'.join(lines)


def _write_immutable(repo, output_dir, files):
    directory = runner.safe(repo, output_dir)
    if directory.exists():
        raise FileExistsError('Refusing to overwrite: '+str(directory))
    directory.mkdir(parents=True,exist_ok=False)
    for filename, binary in files.items():
        if '/' in filename or '\\' in filename:
            raise ValueError('Unsafe output name')
        path=directory/filename
        with path.open('xb') as f:
            f.write(binary);f.flush();os.fsync(f.fileno())
    manifest = {'schema':SCHEMA,'outputs':{name:runner.sha(directory/name) for name in files}}
    runner.write_new(directory/'OUTPUT_HASHES.json',manifest)
    return directory


def save_audit(repo,output_dir,diagnosis):
    body={k:v for k,v in diagnosis.items() if k not in ('rows','inputs','map_coverage')}
    body['generated_at_utc']=datetime.now(timezone.utc).isoformat()
    files={
      'diagnosis.json':(json.dumps(body,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode('utf8'),
      'trajectory_cases.csv':_csv(diagnosis['rows']),
      'map_coverage.csv':_csv(diagnosis['map_coverage']),
      'INPUT_HASHES.json':(json.dumps({'inputs':diagnosis['inputs']},indent=2,ensure_ascii=False)+'\n').encode('utf8'),
      'REPORT.md':_report(diagnosis).encode('utf8'),
    }
    directory = _write_immutable(repo,output_dir,files)
    return {'pass':True,'output_dir':runner.rel(repo,directory),
            'jobs':diagnosis['job_count'],'distinct_maps':diagnosis['map_count'],
            'actual_vlm_used':0,'main_ready':False}


def verify_audit(repo,output_dir):
    directory=runner.safe(repo,output_dir)
    manifest=runner.read(directory/'OUTPUT_HASHES.json')
    issues=[]
    if manifest.get('schema')!=SCHEMA:
        issues.append('Unexpected schema')
    if set(manifest.get('outputs',{}))!={'diagnosis.json','trajectory_cases.csv','map_coverage.csv','INPUT_HASHES.json','REPORT.md'}:
        issues.append('Output filename set mismatch')
    for name, digest in manifest.get('outputs',{}).items():
        path=(directory/name).resolve()
        if path.parent!=directory.resolve() or not path.is_file() or runner.sha(path)!=digest:
            issues.append('Missing/modified output: '+name)
    inputs=runner.read(directory/'INPUT_HASHES.json')['inputs']
    for entry in inputs:
        path=runner.safe(repo,entry['path'])
        if not path.is_file() or runner.sha(path)!=entry['sha256']:
            issues.append('Missing/modified input: '+entry['path'])
    return {'schema':SCHEMA,'pass':not issues,'issues':issues,
            'output_files_checked':len(manifest.get('outputs',{})),
            'input_files_checked':len(inputs),'main_ready':False}


def _choose_evenly(candidates,number,seed):
    # Deterministic pseudorandom choice independent of filesystem order.
    # No outcome/success information is used; avoids cherry picking.
    ordered=sorted(candidates,key=lambda c:hashlib.sha256(
        f"{seed}|{c['map_sha256']}|{c['scenario_sha256']}".encode()).hexdigest())
    return ordered[:number]


def balanced_plan(repo, design_dir, *, cases_per_map=2, seed=42, exclude_plans=(),
                  sensor_range=4., sensor_fov=120.):
    repo=repo.resolve()
    if not 1<=cases_per_map<=10 or type(seed) is not int or seed<0:
        raise ValueError('cases_per_map must be 1..10 and seed nonnegative')
    if sensor_range<=0 or not 0<sensor_fov<=360:
        raise ValueError('Invalid sensor configuration')
    checked, available=runner.chosen_cases(repo,design_dir,'development',None)
    if not checked['pass']:
        raise ValueError('P5.3 verification failed')
    used=set();exclude_manifest=[]
    for previous in exclude_plans:
        path=runner.safe(repo,previous)
        if not path.is_dir():raise FileNotFoundError(path)
        old=runner.check_plan(repo,path,check_live=True)
        if old['config'].get('split')!='development':
            raise ValueError('Only development plans may be used as exclusions')
        exclude_manifest.append({'path':runner.rel(repo,path),'plan_sha256':old['plan_sha256']})
        used.update(j['case']['scenario_sha256'] for j in old['jobs'] if j['identity']['experiment'] in ('E6','E7'))
    buckets=defaultdict(list)
    for c in available:
        if c['scenario_sha256'] in used:continue
        buckets[(c['dataset'],c['map_sha256'])].append(c)
    selected=[]; map_metadata=[]
    for key, cases in sorted(buckets.items(),key=lambda x:(x[1][0]['map_family'],x[1][0]['map_id'])):
        picks=_choose_evenly(cases,cases_per_map,seed)
        selected+=picks
        sample=cases[0]
        map_metadata.append({'map_id':sample['map_id'],'family':sample['map_family'],
            'dataset':sample['dataset'],'available_after_exclusion':len(cases),'selected':len(picks)})
    if not selected:
        raise ValueError('No unused development scenarios available')
    if len({c['scenario_sha256'] for c in selected})!=len(selected):
        raise ValueError('Duplicate selected scenario identity')
    plan=runner.make_plan(repo,design_dir,split='development',experiments=('E6','E7'),
            cases_per_experiment=len(available),mode='off',planner_seeds=(42,),vlm_repeats=1,
            sensor_range=sensor_range,sensor_fov=sensor_fov)
    chosen={c['scenario_sha256'] for c in selected}
    plan['jobs']=[j for j in plan['jobs'] if j['case']['scenario_sha256'] in chosen]
    expected=2*len(selected)
    if len(plan['jobs'])!=expected:
        raise ValueError(f'Unexpected P5.4 selected job count {len(plan["jobs"])} != {expected}')
    plan['sampling']={'strategy':'deterministic_per_map_balanced_DEV_only',
        'seed':seed,'cases_per_map':cases_per_map,'exclude_plans':exclude_manifest,
        'map_coverage':map_metadata,
        'selected_scenario_sha256':sorted(chosen),
        'warning':'No validation/test data. NOT an independent main run.'}
    plan.pop('plan_sha256')
    plan['plan_sha256']=runner.digest(plan)
    result={'schema':SCHEMA,'mode':'off','split':'development',
          'planned_jobs':len(plan['jobs']),'selected_cases':len(selected),
          'selected_maps':len(map_metadata),
          'selected_families':sorted({x['family'] for x in map_metadata}),
          'map_coverage':map_metadata,'excluded_cases':len(used),
          'plan_sha256':plan['plan_sha256'],'api_requests_made':0,'main_ready':False}
    return plan,result


def save_balanced(repo,output_dir,plan):
    path=runner.safe(repo,output_dir)
    if path.exists():raise FileExistsError('Refuse to replace existing plan')
    path.mkdir(parents=True,exist_ok=False)
    runner.write_new(path/'plan.json',plan)
    runner.check_plan(repo,path,check_live=True)
    return runner.rel(repo,path)
